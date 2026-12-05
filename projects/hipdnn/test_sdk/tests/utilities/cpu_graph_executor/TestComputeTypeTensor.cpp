// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>

using namespace hipdnn_test_sdk::detail;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
using hipdnn_test_sdk::utilities::CpuReferenceNotApplicableError;

namespace
{

TensorAttributesT
    makeAttributes(DataType type, std::vector<int64_t> dims, std::vector<int64_t> strides)
{
    TensorAttributesT attributes;
    attributes.data_type = type;
    attributes.dims = std::move(dims);
    attributes.strides = std::move(strides);
    return attributes;
}

// Two rows of three elements, a row stride of four: offset 3 is a padding gap that belongs to
// no element. The element space is 7.
const std::vector<int64_t> PADDED_DIMS = {2, 3};
const std::vector<int64_t> PADDED_STRIDES = {4, 1};
constexpr size_t PADDED_SPACE = 7;
constexpr size_t PADDING_OFFSET = 3;

template <typename ComputeType>
ComputeType& slot(ComputeTypeTensor<ComputeType>& tensor, size_t offset)
{
    return tensor.tensor().memory().hostData()[offset];
}

// Loads `values` (one per logical element of a packed 1-D tensor) as `StorageType`, stores the
// compute copy back into a zeroed buffer, and expects the same bits.
template <typename StorageType>
void expectRoundTripKeepsStorage(DataType type, const std::vector<StorageType>& values)
{
    const auto attributes
        = makeAttributes(type, {static_cast<int64_t>(values.size())}, {int64_t{1}});

    const auto loaded = ComputeTypeTensor<float>::load(attributes, values.data());

    std::vector<StorageType> roundTripped(values.size(), StorageType{});
    loaded.store(attributes, roundTripped.data());

    for(size_t i = 0; i < values.size(); ++i)
    {
        EXPECT_EQ(static_cast<float>(roundTripped[i]), static_cast<float>(values[i]))
            << "Mismatch at element " << i;
    }
}

} // namespace

// A non-packed operand is read through its own strides: each logical element lands where the
// view addresses it.
TEST(TestComputeTypeTensor, LoadAddressesStridedElementsByOperandStrides)
{
    std::array<half, PADDED_SPACE> storage{};
    storage.fill(std::numeric_limits<half>::quiet_NaN());
    for(size_t offset = 0; offset < PADDED_SPACE; ++offset)
    {
        if(offset != PADDING_OFFSET)
        {
            storage[offset] = static_cast<half>(static_cast<float>(offset) + 1.0f);
        }
    }

    auto loaded = ComputeTypeTensor<float>::load(
        makeAttributes(DataType::HALF, PADDED_DIMS, PADDED_STRIDES), storage.data());

    for(int64_t row = 0; row < PADDED_DIMS[0]; ++row)
    {
        for(int64_t column = 0; column < PADDED_DIMS[1]; ++column)
        {
            const auto offset = static_cast<float>((row * PADDED_STRIDES[0]) + column);
            EXPECT_EQ(loaded.tensor().getHostValue(std::vector<int64_t>{row, column}),
                      offset + 1.0f)
                << "Mismatch at (" << row << ", " << column << ")";
        }
    }
}

// Load converts the logical elements only. A padding gap is no element: whatever it holds (here
// NaN; for a boolean operand an invalid bool) must not be read into the compute copy.
TEST(TestComputeTypeTensor, LoadDoesNotReadPaddingGaps)
{
    std::array<half, PADDED_SPACE> storage{};
    storage.fill(static_cast<half>(1.0f));
    storage[PADDING_OFFSET] = std::numeric_limits<half>::quiet_NaN();

    auto loaded = ComputeTypeTensor<float>::load(
        makeAttributes(DataType::HALF, PADDED_DIMS, PADDED_STRIDES), storage.data());

    EXPECT_EQ(slot(loaded, PADDING_OFFSET), 0.0f);
}

// Store writes the logical elements only; the gaps of the operand keep what they held.
TEST(TestComputeTypeTensor, StoreLeavesPaddingGapsUntouched)
{
    const auto attributes = makeAttributes(DataType::HALF, PADDED_DIMS, PADDED_STRIDES);
    const auto sentinel = static_cast<half>(-7.0f);

    std::array<half, PADDED_SPACE> storage{};
    storage.fill(sentinel);

    auto computed = ComputeTypeTensor<float>::output(attributes, storage.data());
    for(int64_t row = 0; row < PADDED_DIMS[0]; ++row)
    {
        for(int64_t column = 0; column < PADDED_DIMS[1]; ++column)
        {
            computed.tensor().setHostValue(static_cast<float>((row * PADDED_STRIDES[0]) + column)
                                               + 1.0f,
                                           std::vector<int64_t>{row, column});
        }
    }
    computed.store(attributes, storage.data());

    for(size_t offset = 0; offset < PADDED_SPACE; ++offset)
    {
        const float expected = offset == PADDING_OFFSET ? -7.0f : static_cast<float>(offset) + 1.0f;
        EXPECT_EQ(static_cast<float>(storage[offset]), expected) << "Mismatch at offset " << offset;
    }
}

TEST(TestComputeTypeTensor, ScalarTensorLoadsAndStores)
{
    const auto attributes = makeAttributes(DataType::HALF, {}, {});

    half source = static_cast<half>(2.5f);
    auto loaded = ComputeTypeTensor<float>::load(attributes, &source);
    EXPECT_EQ(slot(loaded, 0), 2.5f);

    half target = static_cast<half>(0.0f);
    auto computed = ComputeTypeTensor<float>::output(attributes, &target);
    slot(computed, 0) = 3.25f;
    computed.store(attributes, &target);
    EXPECT_EQ(static_cast<float>(target), 3.25f);
}

// A tensor with a zero extent has no element: no operand byte is read or written (the operand
// pointer is null, so any access would crash).
TEST(TestComputeTypeTensor, ZeroSizeTensorTouchesNoOperandMemory)
{
    const auto attributes = makeAttributes(DataType::HALF, {0, 4}, {4, 1});

    auto loaded = ComputeTypeTensor<float>::load(attributes, nullptr);
    auto computed = ComputeTypeTensor<float>::output(attributes, nullptr);
    computed.store(attributes, nullptr);

    EXPECT_EQ(loaded.tensor().dims(), attributes.dims);
    EXPECT_EQ(computed.tensor().dims(), attributes.dims);
}

// More elements than the parallel conversion splits across threads (one thread per 2^15
// elements): every chunk must be converted, none skipped or converted twice.
TEST(TestComputeTypeTensor, LargeTensorLoadConvertsEveryElement)
{
    constexpr size_t COUNT = size_t{1} << 17;
    const auto attributes
        = makeAttributes(DataType::INT32, {static_cast<int64_t>(COUNT)}, {int64_t{1}});

    std::vector<int32_t> storage(COUNT);
    std::iota(storage.begin(), storage.end(), 0);

    auto loaded = ComputeTypeTensor<double>::load(attributes, storage.data());

    size_t mismatches = 0;
    size_t firstMismatch = 0;
    for(size_t i = 0; i < COUNT; ++i)
    {
        if(slot(loaded, i) != static_cast<double>(i))
        {
            firstMismatch = mismatches == 0 ? i : firstMismatch;
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0U) << "First mismatch at element " << firstMismatch;
}

TEST(TestComputeTypeTensor, LargeTensorStoreConvertsEveryElement)
{
    constexpr size_t COUNT = size_t{1} << 17;
    const auto attributes
        = makeAttributes(DataType::INT32, {static_cast<int64_t>(COUNT)}, {int64_t{1}});

    std::vector<int32_t> storage(COUNT, -1);
    auto computed = ComputeTypeTensor<double>::output(attributes, storage.data());
    for(size_t i = 0; i < COUNT; ++i)
    {
        slot(computed, i) = 2.0 * static_cast<double>(i);
    }
    computed.store(attributes, storage.data());

    size_t mismatches = 0;
    size_t firstMismatch = 0;
    for(size_t i = 0; i < COUNT; ++i)
    {
        if(storage[i] != static_cast<int32_t>(2 * i))
        {
            firstMismatch = mismatches == 0 ? i : firstMismatch;
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0U) << "First mismatch at element " << firstMismatch;
}

TEST(TestComputeTypeTensor, RoundTripThroughHalfStorageKeepsEveryValue)
{
    expectRoundTripKeepsStorage<half>(DataType::HALF,
                                      {static_cast<half>(0.0f),
                                       static_cast<half>(-1.5f),
                                       static_cast<half>(0.333251953125f),
                                       static_cast<half>(65504.0f),
                                       static_cast<half>(-65504.0f),
                                       static_cast<half>(6.103515625e-05f)});
}

TEST(TestComputeTypeTensor, RoundTripThroughBfloat16StorageKeepsEveryValue)
{
    expectRoundTripKeepsStorage<bfloat16>(DataType::BFLOAT16,
                                          {static_cast<bfloat16>(0.0f),
                                           static_cast<bfloat16>(-1.5f),
                                           static_cast<bfloat16>(3.140625f),
                                           static_cast<bfloat16>(1.0e30f),
                                           static_cast<bfloat16>(-1.0e-30f)});
}

// A compute value that the storage type cannot hold is rounded to nearest, ties to even: 2049
// lies between the half values 2048 and 2050, 2051 between 2050 and 2052.
TEST(TestComputeTypeTensor, StoreRoundsToNearestEvenIntoHalfStorage)
{
    const auto attributes = makeAttributes(DataType::HALF, {2}, {1});
    std::array<half, 2> storage{};

    auto computed = ComputeTypeTensor<float>::output(attributes, storage.data());
    slot(computed, 0) = 2049.0f;
    slot(computed, 1) = 2051.0f;
    computed.store(attributes, storage.data());

    EXPECT_EQ(static_cast<float>(storage[0]), 2048.0f);
    EXPECT_EQ(static_cast<float>(storage[1]), 2052.0f);
}

// Integer storage truncates toward zero; boolean storage holds "nonzero".
TEST(TestComputeTypeTensor, StoreConvertsToIntegerAndBooleanStorage)
{
    const auto integerAttributes = makeAttributes(DataType::INT8, {3}, {1});
    std::array<int8_t, 3> integers{};
    auto integerValues = ComputeTypeTensor<float>::output(integerAttributes, integers.data());
    slot(integerValues, 0) = 2.9f;
    slot(integerValues, 1) = -2.9f;
    slot(integerValues, 2) = 0.5f;
    integerValues.store(integerAttributes, integers.data());
    EXPECT_EQ(integers[0], 2);
    EXPECT_EQ(integers[1], -2);
    EXPECT_EQ(integers[2], 0);

    const auto booleanAttributes = makeAttributes(DataType::BOOLEAN, {3}, {1});
    std::array<bool, 3> booleans{};
    auto booleanValues = ComputeTypeTensor<float>::output(booleanAttributes, booleans.data());
    slot(booleanValues, 0) = 0.0f;
    slot(booleanValues, 1) = 0.25f;
    slot(booleanValues, 2) = -3.0f;
    booleanValues.store(booleanAttributes, booleans.data());
    EXPECT_FALSE(booleans[0]);
    EXPECT_TRUE(booleans[1]);
    EXPECT_TRUE(booleans[2]);
}

TEST(TestComputeTypeTensor, StorageTypeWithoutNativeTypeThrows)
{
    uint8_t operand = 0;

    for(const auto type : {DataType::INT4, DataType::UNSET})
    {
        const auto attributes = makeAttributes(type, {1}, {1});

        EXPECT_THROW(static_cast<void>(ComputeTypeTensor<float>::load(attributes, &operand)),
                     CpuReferenceNotApplicableError);

        const auto computed = ComputeTypeTensor<float>::output(attributes, &operand);
        EXPECT_THROW(computed.store(attributes, &operand), CpuReferenceNotApplicableError);
    }
}

TEST(TestComputeTypeTensor, ComputeTypeOtherThanFloatingPointThrows)
{
    for(const auto type : {DataType::INT32, DataType::FP8_E4M3, DataType::BOOLEAN})
    {
        EXPECT_THROW(visitComputeType(type, [](auto) {}), CpuReferenceNotApplicableError);
    }
}
