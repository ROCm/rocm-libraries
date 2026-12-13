// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_gpu_ref;

namespace
{

template <typename T>
void fill(Tensor<T>& tensor, float value)
{
    auto* host = tensor.memory().hostData();
    for(size_t i = 0; i < tensor.memory().count(); ++i)
    {
        host[i] = static_cast<T>(value);
    }
}

template <typename T>
double maxAbsOnDevice(Tensor<T>& tensor)
{
    return computeGpuMaxAbs(hipdnn_frontend::getDataTypeEnumFromType<T>(), tensor);
}

template <typename T>
class TestGpuFpReferenceMaxAbs : public ::testing::Test
{
};

using MaxAbsTypes = ::testing::Types<float, half, bfloat16, double>;
TYPED_TEST_SUITE(TestGpuFpReferenceMaxAbs, MaxAbsTypes, );

// The sign must not count: -7 is the largest magnitude.
TYPED_TEST(TestGpuFpReferenceMaxAbs, NegativeValueCountsByMagnitude)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> tensor({3});
    tensor.setHostValue(static_cast<TypeParam>(-7.0f), 0);
    tensor.setHostValue(static_cast<TypeParam>(3.0f), 1);
    tensor.setHostValue(static_cast<TypeParam>(0.5f), 2);

    EXPECT_EQ(maxAbsOnDevice(tensor), 7.0);
}

// A 3.5 planted among ones must come back as exactly 3.5 for each element type. A kernel
// that reads the tensor as another type returns another number. The random tensor must
// give the same maximum as a scan on the host.
TYPED_TEST(TestGpuFpReferenceMaxAbs, ReadsEachElementTypeExactly)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> planted({4, 8, 8});
    fill(planted, 1.0f);
    planted.memory().hostData()[17] = static_cast<TypeParam>(3.5f);
    EXPECT_EQ(maxAbsOnDevice(planted), 3.5);

    Tensor<TypeParam> random({64, 32, 32});
    random.fillWithRandomValues(static_cast<TypeParam>(-4.0f), static_cast<TypeParam>(4.0f), 1);
    double expected = 0.0;
    for(size_t i = 0; i < random.memory().count(); ++i)
    {
        expected = std::max(
            expected,
            std::fabs(static_cast<double>(static_cast<float>(random.memory().hostData()[i]))));
    }
    ASSERT_GT(expected, 3.0);
    EXPECT_EQ(maxAbsOnDevice(random), expected);
}

// 64K elements is 256 blocks. The 8.0 sits in the first block in one case and in the last
// block in the other. The other 255 blocks hold only ones, so a result of 1.0 means the
// fold across blocks lost the block that held the maximum.
TEST(TestGpuFpReferenceMaxAbsReduction, MaximumSurvivesTheFoldAcrossBlocks)
{
    SKIP_IF_NO_DEVICES();

    const int64_t count = 64 * 1024;
    for(const int64_t position : {int64_t{0}, count - 1})
    {
        SCOPED_TRACE("position of the 8.0: " + std::to_string(position));
        Tensor<float> tensor({count});
        fill(tensor, 1.0f);
        tensor.memory().hostData()[position] = 8.0f;

        EXPECT_EQ(maxAbsOnDevice(tensor), 8.0);
    }
}

// Elements the strides skip are not part of the tensor. The gap holds a huge value.
TEST(TestGpuFpReferenceMaxAbsReduction, StridedGapsAreNotRead)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3};
    const std::vector<int64_t> strides = {4, 1};
    Tensor<float> tensor(dims, strides);
    ASSERT_FALSE(tensor.isPacked());

    fill(tensor, 1e30f);
    float value = 1.0f;
    for(int64_t row = 0; row < dims[0]; ++row)
    {
        for(int64_t col = 0; col < dims[1]; ++col)
        {
            tensor(row, col) = value;
            value += 1.0f;
        }
    }

    EXPECT_EQ(maxAbsOnDevice(tensor), 6.0);
}

// A NaN or an Inf anywhere in the tensor must reach the host as a non-finite result.
// The result is NaN for a NaN, and +Inf for an Inf of either sign.
TEST(TestGpuFpReferenceMaxAbsReduction, NanAndInfGiveNonFiniteResult)
{
    SKIP_IF_NO_DEVICES();

    const int64_t count = 64 * 1024;
    const std::vector<std::pair<float, bool>> cases
        = {{std::numeric_limits<float>::quiet_NaN(), true},
           {std::numeric_limits<float>::infinity(), false},
           {-std::numeric_limits<float>::infinity(), false}};
    for(const auto& [planted, isNan] : cases)
    {
        SCOPED_TRACE("planted value: " + std::to_string(planted));
        Tensor<float> tensor({count});
        fill(tensor, 1.0f);
        tensor.memory().hostData()[count / 3] = planted;

        const double result = maxAbsOnDevice(tensor);
        EXPECT_FALSE(std::isfinite(result));
        EXPECT_EQ(std::isnan(result), isNan);
        if(!isNan)
        {
            EXPECT_EQ(result, std::numeric_limits<double>::infinity());
        }
    }
}

// A tensor of zeros has the maximum 0.0, not a leftover start value.
TEST(TestGpuFpReferenceMaxAbsReduction, ZeroTensorGivesExactlyZero)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> tensor({4, 16});
    fill(tensor, 0.0f);

    EXPECT_EQ(maxAbsOnDevice(tensor), 0.0);
}

// A ragged tensor aliases rows of other batches under padded dims, so it is refused.
TEST(TestGpuFpReferenceMaxAbsReduction, RaggedTensorThrows)
{
    const std::vector<int64_t> dims = {2, 2, 3, 2};
    const std::vector<int64_t> strides = {12, 2, 4, 1};
    const std::vector<int32_t> offsets = {0, 8, 20};
    auto offsetTensor = std::make_shared<Tensor<int32_t>>(
        std::vector<int64_t>{static_cast<int64_t>(offsets.size()), 1, 1, 1});
    for(size_t i = 0; i < offsets.size(); ++i)
    {
        offsetTensor->setHostValue(offsets[i], static_cast<int64_t>(i), 0, 0, 0);
    }
    RaggedTensor<float> ragged(dims, strides, SDPA_SEQ_AXIS, offsetTensor);

    EXPECT_THROW(computeGpuMaxAbs(hipdnn_frontend::DataType::FLOAT, ragged), std::invalid_argument);
}

} // namespace
