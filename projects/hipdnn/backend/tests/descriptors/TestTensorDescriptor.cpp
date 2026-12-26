// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "DescriptorTestUtils.hpp"
#include "HipdnnDataType.h"
#include "HipdnnException.hpp"
#include "TensorDescriptorTestUtils.hpp"
#include "TestMacros.hpp"
#include "descriptors/DataTypeConversion.hpp"
#include "descriptors/ScopedDescriptor.hpp"
#include "descriptors/TensorDescriptor.hpp"
#include "hipdnn_backend.h"

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

#include <array>
#include <cstring>
#include <limits>
#include <vector>

using namespace hipdnn_backend;
using namespace hipdnn_backend::test_utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;

class TestTensorDescriptor : public ::testing::Test
{
public:
    std::shared_ptr<TensorDescriptor> getDescriptor() const
    {
        return _wrapper->asDescriptor<TensorDescriptor>();
    }

    void setRequiredAttributes() const
    {
        const auto desc = getDescriptor();
        std::vector<int64_t> dims = {1, 3, 32, 32};
        std::vector<int64_t> strides = {3072, 1024, 32, 1};
        auto dataType = HIPDNN_DATA_FLOAT;

        desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
        desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    }

    void makeFinalized() const
    {
        setRequiredAttributes();
        getDescriptor()->finalize();
    }

protected:
    std::unique_ptr<HipdnnBackendDescriptor> _wrapper = nullptr;

    void SetUp() override
    {
        _wrapper = createDescriptor<TensorDescriptor>();
    }

    void TearDown() override
    {
        _wrapper.reset();
    }
};

// =============================================================================
// Lifecycle Tests
// =============================================================================

TEST_F(TestTensorDescriptor, CreateDescriptor)
{
    const auto desc = getDescriptor();
    ASSERT_NE(desc, nullptr);
    ASSERT_FALSE(desc->isFinalized());
    ASSERT_EQ(desc->getType(), HIPDNN_BACKEND_TENSOR_DESCRIPTOR);
}

TEST_F(TestTensorDescriptor, FinalizeWithRequiredAttributes)
{
    setRequiredAttributes();
    ASSERT_NO_THROW(getDescriptor()->finalize());
    ASSERT_TRUE(getDescriptor()->isFinalized());
    EXPECT_EQ(getDescriptor()->getData().ragged_offset_multiplier, 1);
}

TEST_F(TestTensorDescriptor, FinalizeFailsWithoutDimensions)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    auto dataType = HIPDNN_DATA_FLOAT;

    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, FinalizeFailsWithoutStrides)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> dims = {1, 3, 32, 32};
    auto dataType = HIPDNN_DATA_FLOAT;

    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, FinalizeFailsWithoutDataType)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};

    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());

    ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, FinalizeFailsDimsStridesMismatch)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32}; // Only 3 elements
    auto dataType = HIPDNN_DATA_FLOAT;

    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 3, strides.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
}

struct TensorLayoutParam
{
    const char* name;
    std::array<int64_t, 3> dims;
    std::array<int64_t, 3> strides;
    hipdnnStatus_t status = HIPDNN_STATUS_BAD_PARAM;
    hipdnnDataType_t dataType = HIPDNN_DATA_FLOAT;
};

class TestTensorDescriptorLayout : public TestTensorDescriptor,
                                   public ::testing::WithParamInterface<TensorLayoutParam>
{
};

TEST_P(TestTensorDescriptorLayout, Finalize)
{
    const auto& param = GetParam();
    const auto desc = getDescriptor();
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 3, param.dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 3, param.strides.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &param.dataType);

    if(param.status == HIPDNN_STATUS_SUCCESS)
    {
        desc->finalize();
        EXPECT_TRUE(desc->isFinalized());
    }
    else
    {
        ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), param.status);
        EXPECT_FALSE(desc->isFinalized());
    }
}

namespace
{

constexpr auto OK = HIPDNN_STATUS_SUCCESS;
constexpr auto BAD = HIPDNN_STATUS_BAD_PARAM;
constexpr auto MAX_SIZE = std::numeric_limits<int64_t>::max();
constexpr auto TWO_TO_31 = int64_t{1} << 31;
constexpr auto TWO_TO_61 = int64_t{1} << 61;

constexpr std::array<TensorLayoutParam, 17> LAYOUTS = {{
    {"Packed", {2, 3, 1}, {3, 1, 1}, OK},
    {"Broadcast", {2, 3, 1}, {0, 1, 1}, OK},
    {"Empty", {2, 0, 3}, {3, 3, 1}, OK},
    {"LargestFloatSpan", {TWO_TO_61 - 1, 1, 1}, {1, 1, 1}, OK},
    {"PackedFp4", {MAX_SIZE, 1, 1}, {1, 1, 1}, OK, HIPDNN_DATA_FP4_E2M1},
    {"PackedFp6", {9, 1, 1}, {1, 1, 1}, OK, HIPDNN_DATA_FP6_E2M3_EXT},
    {"Fp8Scale", {2, 3, 1}, {3, 1, 1}, OK, HIPDNN_DATA_FP8_E8M0},
    {"NegativeDim", {2, -1, 4}, {4, 4, 1}},
    {"MinDim", {2, std::numeric_limits<int64_t>::min(), 1}, {1, 1, 1}},
    {"NegativeStride", {2, 3, 1}, {-3, 1, 1}},
    {"EmptyNegativeStride", {2, 0, 1}, {-3, 1, 1}},
    {"ElementCountOverflow", {TWO_TO_31, TWO_TO_31, 4}, {0, 0, 1}},
    {"PackedByteSpanOverflow", {TWO_TO_61, 1, 1}, {1, 1, 1}},
    {"StridedByteSpanOverflow", {2, 1, 1}, {TWO_TO_61 - 1, 1, 1}},
    {"StrideProductOverflow", {3, 1, 1}, {MAX_SIZE, 1, 1}, BAD, HIPDNN_DATA_INT8},
    {"OffsetSumOverflow", {2, 3, 1}, {MAX_SIZE - 2, 2, 1}, BAD, HIPDNN_DATA_INT8},
    {"LastElementOverflow", {2, 1, 1}, {MAX_SIZE, 1, 1}, BAD, HIPDNN_DATA_INT8},
}};

}

INSTANTIATE_TEST_SUITE_P(Layouts,
                         TestTensorDescriptorLayout,
                         ::testing::ValuesIn(LAYOUTS),
                         [](const ::testing::TestParamInfo<TensorLayoutParam>& testCase) {
                             return testCase.param.name;
                         });

TEST_F(TestTensorDescriptor, FinalizeRejectsInvalidByteAlignment)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    for(const auto alignment : {-int64_t{16}, int64_t{0}, int64_t{3}})
    {
        SCOPED_TRACE(alignment);
        desc->setAttribute(HIPDNN_ATTR_TENSOR_BYTE_ALIGNMENT, HIPDNN_TYPE_INT64, 1, &alignment);
        ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
        ASSERT_FALSE(desc->isFinalized());
    }
    const int64_t alignment = 32;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_BYTE_ALIGNMENT, HIPDNN_TYPE_INT64, 1, &alignment);
    desc->finalize();
    EXPECT_TRUE(desc->isFinalized());
}

TEST_F(TestTensorDescriptor, RejectsDataTypeChangeWithStoredValue)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    const std::array<int64_t, 1> scalarLayout = {1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 1, scalarLayout.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 1, scalarLayout.data());
    const float value = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(value), &value);
    const auto originalType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &originalType);

    for(const auto type : {HIPDNN_DATA_DOUBLE, HIPDNN_DATA_INT32})
    {
        SCOPED_TRACE(type);
        ASSERT_THROW_HIPDNN_STATUS(
            desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &type),
            HIPDNN_STATUS_BAD_PARAM);
    }
    desc->finalize();

    float retrieved = 0;
    int64_t byteCount = 0;
    desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(retrieved), &byteCount, &retrieved);
    EXPECT_FLOAT_EQ(retrieved, value);
    EXPECT_EQ(byteCount, static_cast<int64_t>(sizeof(value)));
}

// =============================================================================
// SetAttribute Tests - UNIQUE_ID
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeUniqueId)
{
    const auto desc = getDescriptor();
    int64_t uid = 42;

    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &uid));

    // Verify via getData()
    ASSERT_EQ(desc->getData().uid, 42);
}

TEST_F(TestTensorDescriptor, SetAttributeUniqueIdWrongElementCount)
{
    const auto desc = getDescriptor();
    int64_t uid = 42;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 2, &uid),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeUniqueIdWrongType)
{
    const auto desc = getDescriptor();
    int64_t uid = 42;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_CHAR, 1, &uid),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Tests - NAME
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeName)
{
    const auto desc = getDescriptor();
    const char* name = "test_tensor";

    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, static_cast<int64_t>(strlen(name)), name));

    ASSERT_EQ(desc->getData().name, "test_tensor");
}

TEST_F(TestTensorDescriptor, SetAttributeNameWrongType)
{
    const auto desc = getDescriptor();
    const char* name = "test";

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_INT64, 4, name),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Tests - DATA_TYPE
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeDataType)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_HALF;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType));

    ASSERT_EQ(desc->getData().data_type, hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
}

TEST_F(TestTensorDescriptor, SetAttributeDataTypeWrongElementCount)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 2, &dataType),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeDataTypeWrongType)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_INT64, 1, &dataType),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Tests - DIMENSIONS
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeDimensions)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> dims = {2, 64, 112, 112};

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data()));

    auto& data = desc->getData();
    ASSERT_EQ(data.dims.size(), 4);
    ASSERT_EQ(data.dims[0], 2);
    ASSERT_EQ(data.dims[1], 64);
    ASSERT_EQ(data.dims[2], 112);
    ASSERT_EQ(data.dims[3], 112);
}

TEST_F(TestTensorDescriptor, SetAttributeDimensionsWrongType)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> dims = {1, 2, 3, 4};

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_CHAR, 4, dims.data()),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Tests - STRIDES
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeStrides)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> strides = {802816, 12544, 112, 1};

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data()));

    auto& data = desc->getData();
    ASSERT_EQ(data.strides.size(), 4);
    ASSERT_EQ(data.strides[0], 802816);
    ASSERT_EQ(data.strides[1], 12544);
    ASSERT_EQ(data.strides[2], 112);
    ASSERT_EQ(data.strides[3], 1);
}

TEST_F(TestTensorDescriptor, SetAttributeStridesWrongType)
{
    const auto desc = getDescriptor();
    std::vector<int64_t> strides = {1, 2, 3, 4};

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_BOOLEAN, 4, strides.data()),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Tests - IS_VIRTUAL
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeIsVirtual)
{
    const auto desc = getDescriptor();
    bool isVirtual = true;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_BOOLEAN, 1, &isVirtual));

    ASSERT_EQ(desc->getData().virtual_, true);
}

TEST_F(TestTensorDescriptor, SetAttributeIsVirtualWrongElementCount)
{
    const auto desc = getDescriptor();
    bool isVirtual = true;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_BOOLEAN, 2, &isVirtual),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeIsVirtualWrongType)
{
    const auto desc = getDescriptor();
    bool isVirtual = true;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_INT64, 1, &isVirtual),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// SetAttribute Error Cases
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeFailsNullPointer)
{
    const auto desc = getDescriptor();

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, nullptr),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestTensorDescriptor, SetAttributeFailsAfterFinalize)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t uid = 100;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &uid),
        HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestTensorDescriptor, SetAttributeUnsupported)
{
    const auto desc = getDescriptor();
    int64_t dummy = 0;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_INT64, 1, &dummy),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

// =============================================================================
// GetAttribute Tests - UNIQUE_ID
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeUniqueId)
{
    const auto desc = getDescriptor();
    int64_t uid = 123;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &uid);
    setRequiredAttributes();
    desc->finalize();

    int64_t retrievedUid = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &elementCount, &retrievedUid));

    ASSERT_EQ(retrievedUid, 123);
    ASSERT_EQ(elementCount, 1);
}

// =============================================================================
// GetAttribute Tests - NAME
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeName)
{
    const auto desc = getDescriptor();
    const char* name = "my_tensor";
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, static_cast<int64_t>(strlen(name)), name);
    setRequiredAttributes();
    desc->finalize();

    std::array<char, 64> buffer = {0};
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, 64, &elementCount, buffer.data()));

    ASSERT_STREQ(buffer.data(), "my_tensor");
}

TEST_F(TestTensorDescriptor, GetAttributeNamePartialCopy)
{
    const auto desc = getDescriptor();
    const char* name = "this_is_a_long_tensor_name";
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, static_cast<int64_t>(strlen(name)), name);
    setRequiredAttributes();
    desc->finalize();

    std::array<char, 10> buffer = {0};
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, 10, &elementCount, buffer.data()));

    // Should copy 9 characters + null terminator within the 10-byte buffer
    ASSERT_EQ(elementCount, 10);
    ASSERT_STREQ(buffer.data(), "this_is_a");
}

// =============================================================================
// GetAttribute Tests - DATA_TYPE
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeDataType)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BFLOAT16;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    hipdnnDataType_t retrievedType = HIPDNN_DATA_FLOAT;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &elementCount, &retrievedType));

    ASSERT_EQ(retrievedType, HIPDNN_DATA_BFLOAT16);
    ASSERT_EQ(elementCount, 1);
}

// =============================================================================
// GetAttribute Tests - DIMENSIONS
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeDimensions)
{
    makeFinalized();
    const auto desc = getDescriptor();

    std::vector<int64_t> dims(4);
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, &elementCount, dims.data()));

    ASSERT_EQ(elementCount, 4);
    ASSERT_EQ(dims[0], 1);
    ASSERT_EQ(dims[1], 3);
    ASSERT_EQ(dims[2], 32);
    ASSERT_EQ(dims[3], 32);
}

TEST_F(TestTensorDescriptor, GetAttributeDimensionsPartialCopy)
{
    makeFinalized();
    const auto desc = getDescriptor();

    std::vector<int64_t> dims(2);
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 2, &elementCount, dims.data()));

    // Should only copy 2 elements
    ASSERT_EQ(elementCount, 2);
    ASSERT_EQ(dims[0], 1);
    ASSERT_EQ(dims[1], 3);
}

// =============================================================================
// GetAttribute Tests - STRIDES
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeStrides)
{
    makeFinalized();
    const auto desc = getDescriptor();

    std::vector<int64_t> strides(4);
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, &elementCount, strides.data()));

    ASSERT_EQ(elementCount, 4);
    ASSERT_EQ(strides[0], 3072);
    ASSERT_EQ(strides[1], 1024);
    ASSERT_EQ(strides[2], 32);
    ASSERT_EQ(strides[3], 1);
}

// =============================================================================
// GetAttribute Tests - IS_VIRTUAL
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeIsVirtual)
{
    const auto desc = getDescriptor();
    bool isVirtual = true;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_BOOLEAN, 1, &isVirtual);
    setRequiredAttributes();
    desc->finalize();

    bool retrievedVirtual = false;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_BOOLEAN, 1, &elementCount, &retrievedVirtual));

    ASSERT_EQ(retrievedVirtual, true);
    ASSERT_EQ(elementCount, 1);
}

// =============================================================================
// GetAttribute Error Cases
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeFailsBeforeFinalize)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();

    int64_t uid = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, nullptr, &uid),
        HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestTensorDescriptor, GetAttributeFailsNullPointer)
{
    makeFinalized();
    const auto desc = getDescriptor();

    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, nullptr, nullptr),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestTensorDescriptor, GetAttributeUnsupported)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t dummy = 0;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_INT64, 1, nullptr, &dummy),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestTensorDescriptor, GetAttributeWrongType)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t uid = 0;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_CHAR, 1, nullptr, &uid),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, GetAttributeQueryFailsNullElementCount)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t uid = 0;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 0, nullptr, &uid),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

// =============================================================================
// GetAttribute Tests - elementCount output with nullptr
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeElementCountNullable)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t uid = 0;
    // elementCount is nullptr - should still work
    ASSERT_NO_THROW(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, nullptr, &uid));
}

// =============================================================================
// GetAttribute Tests - Two-Call Query Pattern
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeDimensionsQueryReturnsSize)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, 4);
}

TEST_F(TestTensorDescriptor, GetAttributeStridesQueryReturnsSize)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, 4);
}

TEST_F(TestTensorDescriptor, GetAttributeUniqueIdQueryReturnsOne)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, 1);
}

TEST_F(TestTensorDescriptor, GetAttributeDataTypeQueryReturnsOne)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, 1);
}

TEST_F(TestTensorDescriptor, GetAttributeIsVirtualQueryReturnsOne)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_IS_VIRTUAL, HIPDNN_TYPE_BOOLEAN, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, 1);
}

TEST_F(TestTensorDescriptor, GetAttributeDimensionsQueryThenRetrieve)
{
    makeFinalized();
    const auto desc = getDescriptor();

    // First call: query the size
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 0, &elementCount, nullptr));
    ASSERT_EQ(elementCount, 4);

    // Second call: retrieve the data
    std::vector<int64_t> dims(static_cast<size_t>(elementCount));
    int64_t retrievedCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS,
                                       HIPDNN_TYPE_INT64,
                                       elementCount,
                                       &retrievedCount,
                                       dims.data()));

    ASSERT_EQ(retrievedCount, 4);
    ASSERT_EQ(dims[0], 1);
    ASSERT_EQ(dims[1], 3);
    ASSERT_EQ(dims[2], 32);
    ASSERT_EQ(dims[3], 32);
}

TEST_F(TestTensorDescriptor, GetAttributeNameQueryReturnsSize)
{
    const auto desc = getDescriptor();
    const char* name = "test_tensor";
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, static_cast<int64_t>(strlen(name)), name);
    setRequiredAttributes();
    desc->finalize();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, static_cast<int64_t>(strlen("test_tensor") + 1));
}

TEST_F(TestTensorDescriptor, GetAttributeNameQueryThenRetrieve)
{
    const auto desc = getDescriptor();
    const char* name = "test_tensor";
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, static_cast<int64_t>(strlen(name)), name);
    setRequiredAttributes();
    desc->finalize();

    // First call: query the size
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_NAME_EXT, HIPDNN_TYPE_CHAR, 0, &elementCount, nullptr));
    ASSERT_EQ(elementCount, static_cast<int64_t>(strlen("test_tensor") + 1));

    // Second call: retrieve the data
    std::vector<char> buffer(static_cast<size_t>(elementCount));
    int64_t retrievedCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_NAME_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       elementCount,
                                       &retrievedCount,
                                       buffer.data()));

    ASSERT_STREQ(buffer.data(), "test_tensor");
    ASSERT_EQ(retrievedCount, elementCount);
}

TEST_F(TestTensorDescriptor, GetAttributeValueFloat32QueryReturnsSize)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    float setVal = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &setVal);
    desc->finalize();

    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, 0, &elementCount, nullptr));

    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(float)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueFloat32QueryThenRetrieve)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    float setVal = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &setVal);
    desc->finalize();

    // First call: query the size
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, 0, &elementCount, nullptr));
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(float)));

    // Second call: retrieve the data
    float retrieved = 0.0f;
    int64_t retrievedCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, elementCount, &retrievedCount, &retrieved));

    ASSERT_FLOAT_EQ(retrieved, 1.5f);
    ASSERT_EQ(retrievedCount, static_cast<int64_t>(sizeof(float)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueQueryFailsWhenNotSet)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t elementCount = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(
            HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, 0, &elementCount, nullptr),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, IsByValueReturnsFalseWhenNoValueSet)
{
    makeFinalized();
    const auto desc = getDescriptor();

    bool isByValue = true;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_IS_BY_VALUE, HIPDNN_TYPE_BOOLEAN, 1, &count, &isByValue));
    EXPECT_FALSE(isByValue);
}

TEST_F(TestTensorDescriptor, IsByValueReturnsTrueWhenValueSet)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    float val = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val);
    desc->finalize();

    bool isByValue = false;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_IS_BY_VALUE, HIPDNN_TYPE_BOOLEAN, 1, &count, &isByValue));
    EXPECT_TRUE(isByValue);
}

// =============================================================================
// SetAttribute Tests - VALUE (pass-by-value)
// =============================================================================

TEST_F(TestTensorDescriptor, SetAttributeValueFloat32)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    float val = 1.5f;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val));

    auto* stored = desc->getData().value.AsFloat32Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_FLOAT_EQ(stored->value(), 1.5f);
}

TEST_F(TestTensorDescriptor, SetAttributeValueDouble)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_DOUBLE;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    double val = 2.718281828;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(double), &val));

    auto* stored = desc->getData().value.AsFloat64Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_DOUBLE_EQ(stored->value(), 2.718281828);
}

TEST_F(TestTensorDescriptor, SetAttributeValueInt32)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT32;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    int32_t val = 42;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int32_t), &val));

    auto* stored = desc->getData().value.AsInt32Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), 42);
}

TEST_F(TestTensorDescriptor, SetAttributeValueInt64)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT64;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    int64_t val = 123456789012345LL;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int64_t), &val));

    auto* stored = desc->getData().value.AsInt64Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), 123456789012345LL);
}

TEST_F(TestTensorDescriptor, SetAttributeValueBoolean)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BOOLEAN;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    bool val = true;

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(bool), &val));

    auto* stored = desc->getData().value.AsBoolValue();
    ASSERT_NE(stored, nullptr);
    ASSERT_TRUE(stored->value());
}

TEST_F(TestTensorDescriptor, SetGetValueBoolean)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BOOLEAN;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    bool setVal = true;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(bool), &setVal));

    auto* stored = desc->getData().value.AsBoolValue();
    ASSERT_NE(stored, nullptr);
    ASSERT_TRUE(stored->value());

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    bool retrieved = false;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(bool), &elementCount, &retrieved));
    ASSERT_TRUE(retrieved);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(bool)));
}

TEST_F(TestTensorDescriptor, SetAttributeValueFloat16)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_HALF;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    hipdnn_data_sdk::types::half val(1.5f);

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(val), &val));

    auto* stored = desc->getData().value.AsFloat16Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_FLOAT_EQ(stored->value(), 1.5f);
}

TEST_F(TestTensorDescriptor, SetAttributeValueBFloat16)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BFLOAT16;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    hipdnn_data_sdk::types::bfloat16 val(1.5f);

    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(val), &val));

    auto* stored = desc->getData().value.AsBFloat16Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_FLOAT_EQ(stored->value(), 1.5f);
}

TEST_F(TestTensorDescriptor, SetAttributeValueWrongElementCount)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    float val = 1.0f;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, 2, &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeValueUnsupportedType)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    bool val = true;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeValueFailsWithoutDataType)
{
    const auto desc = getDescriptor();
    float val = 1.0f;

    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, SetAttributeValueOverwritesPrevious)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    float val1 = 1.0f;
    float val2 = 2.0f;

    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val1);
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val2);

    auto* stored = desc->getData().value.AsFloat32Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_FLOAT_EQ(stored->value(), 2.0f);
}

TEST_F(TestTensorDescriptor, SetAttributeValueCopiesData)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    {
        float val = 3.14f;
        desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &val);
    }
    // val is out of scope — descriptor must have its own copy
    auto* stored = desc->getData().value.AsFloat32Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_FLOAT_EQ(stored->value(), 3.14f);
}

// =============================================================================
// GetAttribute Tests - VALUE
// =============================================================================

TEST_F(TestTensorDescriptor, GetAttributeValueFloat32)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    float setVal = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &setVal);
    desc->finalize();

    float retrieved = 0.0f;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &elementCount, &retrieved));

    ASSERT_FLOAT_EQ(retrieved, 1.5f);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(float)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueDouble)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_DOUBLE;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    double setVal = 2.718281828;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(double), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    double retrieved = 0.0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(double), &elementCount, &retrieved));

    ASSERT_DOUBLE_EQ(retrieved, 2.718281828);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(double)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueInt32)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT32;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    int32_t setVal = 42;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int32_t), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    int32_t retrieved = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(int32_t),
                                       &elementCount,
                                       &retrieved));

    ASSERT_EQ(retrieved, 42);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(int32_t)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueInt64)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT64;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    int64_t setVal = 123456789012345LL;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int64_t), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    int64_t retrieved = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(int64_t),
                                       &elementCount,
                                       &retrieved));

    ASSERT_EQ(retrieved, 123456789012345LL);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(int64_t)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueBoolean)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BOOLEAN;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    bool setVal = true;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(bool), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    bool retrieved = false;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(bool), &elementCount, &retrieved));

    ASSERT_TRUE(retrieved);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(bool)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueFloat16)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_HALF;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    hipdnn_data_sdk::types::half setVal(1.5f);
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(setVal), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    hipdnn_data_sdk::types::half retrieved(0.0f);
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(retrieved),
                                       &elementCount,
                                       &retrieved));

    ASSERT_FLOAT_EQ(static_cast<float>(retrieved), 1.5f);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(retrieved)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueBFloat16)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_BFLOAT16;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);
    hipdnn_data_sdk::types::bfloat16 setVal(1.5f);
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(setVal), &setVal);

    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    hipdnn_data_sdk::types::bfloat16 retrieved(0.0f);
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(retrieved),
                                       &elementCount,
                                       &retrieved));

    ASSERT_FLOAT_EQ(static_cast<float>(retrieved), 1.5f);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(retrieved)));
}

TEST_F(TestTensorDescriptor, GetAttributeValueNotSet)
{
    makeFinalized();
    const auto desc = getDescriptor();

    float val = 0.0f;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(
            HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), nullptr, &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestTensorDescriptor, GetAttributeValueWrongAttributeType)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    float setVal = 1.0f;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(float), &setVal);
    desc->finalize();

    float retrieved = 0.0f;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, nullptr, &retrieved),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// ToString Test
// =============================================================================

TEST_F(TestTensorDescriptor, ToStringContainsExpectedInfo)
{
    const auto desc = getDescriptor();
    int64_t uid = 999;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &uid);
    setRequiredAttributes();

    const std::string str = desc->toString();
    ASSERT_NE(str.find("TensorDescriptor"), std::string::npos);
    ASSERT_NE(str.find("999"), std::string::npos);
}

TEST_F(TestTensorDescriptor, ToStringValueBool)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    auto dataType = HIPDNN_DATA_BOOLEAN;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    bool valTrue = true;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(valTrue), &valTrue);
    ASSERT_NE(desc->toString().find("value=true"), std::string::npos);

    bool valFalse = false;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(valFalse), &valFalse);
    ASSERT_NE(desc->toString().find("value=false"), std::string::npos);
}

TEST_F(TestTensorDescriptor, ToStringHandlesUnsetDataType)
{
    const auto desc = getDescriptor();
    // Do not set data type — it remains UNSET

    std::string str;
    ASSERT_NO_THROW(str = desc->toString());
    ASSERT_NE(str.find("UNSET"), std::string::npos);
}

// =============================================================================
// Data Type Round-Trip Tests
// =============================================================================

struct DataTypeRoundTripParam
{
    hipdnnDataType_t apiType;
    DataType sdkType;
    const char* name;
};

class TestTensorDescriptorDataTypeRoundTrip
    : public ::testing::TestWithParam<DataTypeRoundTripParam>
{
protected:
    std::unique_ptr<HipdnnBackendDescriptor> _wrapper = nullptr;

    void SetUp() override
    {
        _wrapper = createDescriptor<TensorDescriptor>();
    }

    std::shared_ptr<TensorDescriptor> getDescriptor() const
    {
        return _wrapper->asDescriptor<TensorDescriptor>();
    }
};

TEST_P(TestTensorDescriptorDataTypeRoundTrip, SetAndGetDataType)
{
    const auto param = GetParam();
    const auto desc = getDescriptor();

    // Set the data type
    auto dataType = param.apiType;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType));

    // Verify internal SDK type
    ASSERT_EQ(desc->getData().data_type, param.sdkType);

    // Finalize so we can call getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    // Get the data type back
    hipdnnDataType_t retrieved = HIPDNN_DATA_FLOAT;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &elementCount, &retrieved));

    ASSERT_EQ(retrieved, param.apiType);
    ASSERT_EQ(elementCount, 1);
}

INSTANTIATE_TEST_SUITE_P(
    AllDataTypes,
    TestTensorDescriptorDataTypeRoundTrip,
    ::testing::Values(DataTypeRoundTripParam{HIPDNN_DATA_FLOAT, DataType::FLOAT, "Float"},
                      DataTypeRoundTripParam{HIPDNN_DATA_DOUBLE, DataType::DOUBLE, "Double"},
                      DataTypeRoundTripParam{HIPDNN_DATA_HALF, DataType::HALF, "Half"},
                      DataTypeRoundTripParam{HIPDNN_DATA_INT8, DataType::INT8, "Int8"},
                      DataTypeRoundTripParam{HIPDNN_DATA_INT32, DataType::INT32, "Int32"},
                      DataTypeRoundTripParam{HIPDNN_DATA_UINT8, DataType::UINT8, "Uint8"},
                      DataTypeRoundTripParam{HIPDNN_DATA_BFLOAT16, DataType::BFLOAT16, "BFloat16"},
                      DataTypeRoundTripParam{HIPDNN_DATA_FP8_E4M3, DataType::FP8_E4M3, "Fp8E4M3"},
                      DataTypeRoundTripParam{HIPDNN_DATA_FP8_E5M2, DataType::FP8_E5M2, "Fp8E5M2"},
                      DataTypeRoundTripParam{HIPDNN_DATA_INT64, DataType::INT64, "Int64"},
                      DataTypeRoundTripParam{HIPDNN_DATA_BOOLEAN, DataType::BOOLEAN, "Boolean"}),
    [](const ::testing::TestParamInfo<DataTypeRoundTripParam>& info) { return info.param.name; });

// =============================================================================
// Pass-By-Value Native Type Tests
// =============================================================================

TEST_F(TestTensorDescriptor, SetGetValueUint8)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_UINT8;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    uint8_t setVal = 200;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(uint8_t), &setVal));

    auto* stored = desc->getData().value.AsFloat8Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), 200);

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    uint8_t retrieved = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(uint8_t),
                                       &elementCount,
                                       &retrieved));
    ASSERT_EQ(retrieved, 200);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(uint8_t)));
}

TEST_F(TestTensorDescriptor, SetGetValueInt8)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT8;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    int8_t setVal = -42;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int8_t), &setVal));

    auto* stored = desc->getData().value.AsFloat8Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), static_cast<uint8_t>(static_cast<int8_t>(-42)));

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    int8_t retrieved = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int8_t), &elementCount, &retrieved));
    ASSERT_EQ(retrieved, -42);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(int8_t)));
}

TEST_F(TestTensorDescriptor, SetGetValueFp8E4M3)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FP8_E4M3;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    auto setVal = hipdnn_data_sdk::types::fp8_e4m3(1.5f);
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(setVal), &setVal));

    auto* stored = desc->getData().value.AsFloat8Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), setVal.data);

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    hipdnn_data_sdk::types::fp8_e4m3 retrieved;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(retrieved),
                                       &elementCount,
                                       &retrieved));
    ASSERT_EQ(retrieved.data, setVal.data);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(retrieved)));
}

TEST_F(TestTensorDescriptor, SetGetValueFp8E5M2)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_FP8_E5M2;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    auto setVal = hipdnn_data_sdk::types::fp8_e5m2(1.5f);
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(setVal), &setVal));

    auto* stored = desc->getData().value.AsFloat8Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), setVal.data);

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    hipdnn_data_sdk::types::fp8_e5m2 retrieved;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(retrieved),
                                       &elementCount,
                                       &retrieved));
    ASSERT_EQ(retrieved.data, setVal.data);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(retrieved)));
}

TEST_F(TestTensorDescriptor, SetGetValueInt64)
{
    const auto desc = getDescriptor();
    auto dataType = HIPDNN_DATA_INT64;
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    int64_t setVal = 9876543210LL;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_TENSOR_VALUE_EXT, HIPDNN_TYPE_CHAR, sizeof(int64_t), &setVal));

    auto* stored = desc->getData().value.AsInt64Value();
    ASSERT_NE(stored, nullptr);
    ASSERT_EQ(stored->value(), 9876543210LL);

    // Round-trip through getAttribute
    std::vector<int64_t> dims = {1, 3, 32, 32};
    std::vector<int64_t> strides = {3072, 1024, 32, 1};
    desc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS, HIPDNN_TYPE_INT64, 4, dims.data());
    desc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES, HIPDNN_TYPE_INT64, 4, strides.data());
    desc->finalize();

    int64_t retrieved = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_VALUE_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       sizeof(int64_t),
                                       &elementCount,
                                       &retrieved));
    ASSERT_EQ(retrieved, 9876543210LL);
    ASSERT_EQ(elementCount, static_cast<int64_t>(sizeof(int64_t)));
}

TEST_F(TestTensorDescriptor, SetGetByteAlignment)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    desc->finalize();

    // Default alignment is 16
    int64_t alignment = 0;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_TENSOR_BYTE_ALIGNMENT, HIPDNN_TYPE_INT64, 1, &elementCount, &alignment));
    EXPECT_EQ(elementCount, 1);
    EXPECT_EQ(alignment, 16);
}

class TestTensorDescriptorInvalidRaggedMultiplier : public TestTensorDescriptor,
                                                    public ::testing::WithParamInterface<int64_t>
{
};

TEST_P(TestTensorDescriptorInvalidRaggedMultiplier, FinalizeRejectsInvalidMultiplier)
{
    const auto desc = getDescriptor();
    setRequiredAttributes();
    const auto multiplier = GetParam();
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER, HIPDNN_TYPE_INT64, 1, &multiplier);

    ASSERT_THROW_HIPDNN_STATUS(desc->finalize(), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(desc->isFinalized());
}

INSTANTIATE_TEST_SUITE_P(WithoutRaggedOffset,
                         TestTensorDescriptorInvalidRaggedMultiplier,
                         ::testing::Values(int64_t{0}, int64_t{-1}, int64_t{2}));

TEST_F(TestTensorDescriptor, SetGetRaggedOffsetDesc)
{
    const auto desc = getDescriptor();

    // Before setting: elementCount should be 0 (unset)
    setRequiredAttributes();
    desc->finalize();

    TensorDescriptor offsetDesc;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &elementCount,
                                       &offsetDesc));
    EXPECT_EQ(elementCount, 0);
}

TEST_F(TestTensorDescriptor, SetUnfinalizedRaggedOffset)
{

    const auto desc = getDescriptor();

    const int64_t uid = 7;
    const std::vector<int64_t> dims = {8, 1};
    const std::vector<int64_t> strides = {1, 1};
    const hipdnnDataType_t dataType = HIPDNN_DATA_FP8_E4M3;

    const auto wrapper = createDescriptor<TensorDescriptor>();
    const auto tensorDesc = wrapper->asDescriptor<TensorDescriptor>();

    tensorDesc->setAttribute(HIPDNN_ATTR_TENSOR_UNIQUE_ID, HIPDNN_TYPE_INT64, 1, &uid);
    tensorDesc->setAttribute(HIPDNN_ATTR_TENSOR_DIMENSIONS,
                             HIPDNN_TYPE_INT64,
                             static_cast<int64_t>(dims.size()),
                             dims.data());
    tensorDesc->setAttribute(HIPDNN_ATTR_TENSOR_STRIDES,
                             HIPDNN_TYPE_INT64,
                             static_cast<int64_t>(strides.size()),
                             strides.data());
    tensorDesc->setAttribute(HIPDNN_ATTR_TENSOR_DATA_TYPE, HIPDNN_TYPE_DATA_TYPE, 1, &dataType);

    auto rawOffset = wrapper.get();

    ASSERT_ANY_THROW(desc->setAttribute(HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                                        HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                        1,
                                        static_cast<void*>(&rawOffset)));
}

TEST_F(TestTensorDescriptor, SetRaggedOffsetDescStored)
{
    const auto desc = getDescriptor();

    const int64_t uid = 7;
    const std::vector<int64_t> dims = {2, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1, 1, 1};
    const hipdnnDataType_t dataType = HIPDNN_DATA_INT64;

    const auto offsetTensor = test_utilities::createFinalizedTensor(uid, dims, strides, dataType);
    auto rawOffset = offsetTensor.get();

    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       static_cast<void*>(&rawOffset)));

    ASSERT_TRUE(desc->getRaggedOffsetDesc());
    EXPECT_EQ(desc->getRaggedOffsetDesc()->getData().data_type, toSdkDataType(dataType));
    EXPECT_EQ(desc->getRaggedOffsetDesc()->getData().dims, dims);
    EXPECT_EQ(desc->getRaggedOffsetDesc()->getData().strides, strides);
    ASSERT_TRUE(desc->getData().ragged_offset_tensor_uid.has_value());
    EXPECT_EQ(desc->getData().ragged_offset_tensor_uid.value(), uid);
    ASSERT_FALSE(desc->getRaggedOffsetDesc()->getData().ragged_offset_tensor_uid.has_value());

    setRequiredAttributes();
    const int64_t multiplier = 2;
    desc->setAttribute(
        HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER, HIPDNN_TYPE_INT64, 1, &multiplier);
    desc->finalize();

    ScopedDescriptor retrievedDesc;
    int64_t elementCount = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &elementCount,
                                       static_cast<void*>(retrievedDesc.getPtr())));

    const auto retrievedTensorDesc = HipdnnBackendDescriptor::unpackDescriptor<TensorDescriptor>(
        static_cast<void*>(retrievedDesc.getPtr()),
        HIPDNN_STATUS_INTERNAL_ERROR,
        "Failed to unpack retrieved ragged offset desc");

    EXPECT_EQ(elementCount, 1);
    EXPECT_EQ(desc->getRaggedOffsetDesc()->getData(), retrievedTensorDesc->getData());
    EXPECT_EQ(desc->getData().ragged_offset_multiplier, multiplier);
}
