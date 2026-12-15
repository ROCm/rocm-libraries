// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_common_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleFwd.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

#include <cmath>
#include <limits>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_test_sdk::utilities;
using hipdnn_test_sdk::detail::safeTestTypeCast;

namespace
{

template <typename Type>
void fillValues(Tensor<Type>& tensor, const std::vector<float>& values)
{
    ASSERT_EQ(static_cast<size_t>(tensor.elementCount()), values.size());
    auto* data = tensor.memory().hostData();
    for(size_t i = 0; i < values.size(); ++i)
    {
        data[i] = safeTestTypeCast<Type>(values[i]);
    }
    tensor.memory().markHostModified();
}

template <typename Type>
void expectTensorValues(const Tensor<Type>& tensor, const std::vector<float>& expected)
{
    ASSERT_EQ(static_cast<size_t>(tensor.elementCount()), expected.size());
    const auto* data = tensor.memory().hostData();
    for(size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_FLOAT_EQ(static_cast<float>(data[i]), expected[i]) << "Mismatch at index " << i;
    }
}

} // namespace

TEST(TestCpuFpReferenceResampleFwd, MaxPoolProducesValuesAndIndices)
{
    Tensor<float> x({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});
    Tensor<int32_t> index({1, 1, 2, 2});

    fillValues(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {0, 0}, {1, 1}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD, &index);

    expectTensorValues(y, {5.0f, 6.0f, 8.0f, 9.0f});
    expectTensorValues(index, {4.0f, 5.0f, 7.0f, 8.0f});
}

TEST(TestCpuFpReferenceResampleFwd, AverageExcludePaddingUsesValidElementCount)
{
    Tensor<float> x({1, 1, 2, 2});
    Tensor<float> y({1, 1, 2, 2});

    fillValues(x, {1.0f, 2.0f, 3.0f, 4.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {1, 1}, {1, 1}, {2, 2}, ResampleMode::AVGPOOL_EXCLUDE_PADDING, PaddingMode::ZERO_PAD);

    expectTensorValues(y, {1.0f, 1.5f, 2.0f, 2.5f});
}

TEST(TestCpuFpReferenceResampleFwd, AverageIncludePaddingUsesWindowElementCount)
{
    Tensor<float> x({1, 1, 2, 2});
    Tensor<float> y({1, 1, 2, 2});

    fillValues(x, {1.0f, 2.0f, 3.0f, 4.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {1, 1}, {1, 1}, {2, 2}, ResampleMode::AVGPOOL_INCLUDE_PADDING, PaddingMode::ZERO_PAD);

    expectTensorValues(y, {0.25f, 0.75f, 1.0f, 2.5f});
}

TEST(TestCpuFpReferenceResampleFwd, MaxPoolNegativeInfinityPaddingIgnoresPadding)
{
    Tensor<float> x({1, 1, 2, 2});
    Tensor<float> y({1, 1, 2, 2});
    Tensor<int32_t> index({1, 1, 2, 2});

    fillValues(x, {-4.0f, -3.0f, -2.0f, -1.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {1, 1}, {1, 1}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::NEG_INF_PAD, &index);

    expectTensorValues(y, {-4.0f, -3.0f, -2.0f, -1.0f});
    expectTensorValues(index, {0.0f, 1.0f, 2.0f, 3.0f});
}

TEST(TestCpuFpReferenceResampleFwd, MaxPoolSelectsFirstLowestValue)
{
    Tensor<float> x({1, 1, 1, 2});
    Tensor<float> y({1, 1, 1, 1});
    Tensor<int32_t> index({1, 1, 1, 1});

    fillValues(x, {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {0, 0}, {1, 1}, {1, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD, &index);

    expectTensorValues(y, {std::numeric_limits<float>::lowest()});
    expectTensorValues(index, {0.0f});
}

TEST(TestCpuFpReferenceResampleFwd, AveragePropagatesNanAndInfinity)
{
    Tensor<float> x({1, 1, 1, 2});
    Tensor<float> y({1, 1, 1, 2});

    auto* xData = x.memory().hostData();
    xData[0] = std::numeric_limits<float>::quiet_NaN();
    xData[1] = std::numeric_limits<float>::infinity();
    x.memory().markHostModified();

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {0, 0}, {1, 1}, {1, 1}, ResampleMode::AVGPOOL_EXCLUDE_PADDING, PaddingMode::ZERO_PAD);

    EXPECT_TRUE(std::isnan(y.getHostValue({0, 0, 0, 0})));
    EXPECT_EQ(y.getHostValue({0, 0, 0, 1}), std::numeric_limits<float>::infinity());
}

TEST(TestCpuFpReferenceResampleFwd, MaxPoolAllNegativeInfinityPaddingKeepsSentinel)
{
    Tensor<float> x({1, 1, 1, 1});
    Tensor<float> y({1, 1, 1, 1});
    Tensor<int32_t> index({1, 1, 1, 1});

    fillValues(x, {1.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {2, 2}, {1, 1}, {1, 1}, ResampleMode::MAXPOOL, PaddingMode::NEG_INF_PAD, &index);

    expectTensorValues(y, {std::numeric_limits<float>::lowest()});
    expectTensorValues(index, {-1.0f});
}

TEST(TestCpuFpReferenceResampleFwd, SupportsChannelLastStrides)
{
    Tensor<float> x({1, 2, 3, 3}, TensorLayout::NHWC);
    Tensor<float> y({1, 2, 2, 2}, TensorLayout::NHWC);

    fillValues(x,
               {1.0f,
                10.0f,
                2.0f,
                20.0f,
                3.0f,
                30.0f,
                4.0f,
                40.0f,
                5.0f,
                50.0f,
                6.0f,
                60.0f,
                7.0f,
                70.0f,
                8.0f,
                80.0f,
                9.0f,
                90.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {0, 0}, {1, 1}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD);

    expectTensorValues(y, {5.0f, 50.0f, 6.0f, 60.0f, 8.0f, 80.0f, 9.0f, 90.0f});
}

TEST(TestCpuFpReferenceResampleFwd, SupportsOneDimensionalSpatial)
{
    Tensor<float> x({1, 2, 4});
    Tensor<float> y({1, 2, 2});
    Tensor<int32_t> index({1, 2, 2});

    fillValues(x, {1.0f, 5.0f, 3.0f, 2.0f, -2.0f, -1.0f, -3.0f, -4.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {0}, {1}, {2}, {3}, ResampleMode::MAXPOOL, PaddingMode::NEG_INF_PAD, &index);

    expectTensorValues(y, {5.0f, 3.0f, -1.0f, -3.0f});
    expectTensorValues(index, {1.0f, 2.0f, 1.0f, 2.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {0}, {1}, {2}, {3}, ResampleMode::AVGPOOL_EXCLUDE_PADDING, PaddingMode::ZERO_PAD);
    expectTensorValues(y, {3.0f, 2.5f, -2.0f, -3.5f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        x, y, {0}, {1}, {2}, {3}, ResampleMode::AVGPOOL_INCLUDE_PADDING, PaddingMode::ZERO_PAD);
    expectTensorValues(y, {3.0f, 5.0f / 3.0f, -2.0f, -7.0f / 3.0f});
}

TEST(TestCpuFpReferenceResampleFwd, AsymmetricPreAndPostPadding)
{
    Tensor<float> x({1, 1, 2, 3});
    Tensor<float> y({1, 1, 2, 2});
    Tensor<int32_t> index({1, 1, 2, 2});

    fillValues(x, {-4.0f, -2.0f, -1.0f, -3.0f, -5.0f, -6.0f});

    // Window 3x3, stride 2x2, prePadding {1, 0}, postPadding {2, 2}
    // Out(0,0): inH in [-1,0,1] (2 valid rows), inW in [0,1,2] (3 valid cols) -> 6 valid
    // Out(0,1): inH in [-1,0,1] (2 valid rows), inW in [2,3,4] (1 valid col) -> 2 valid
    // Out(1,0): inH in [1,2,3] (1 valid row), inW in [0,1,2] (3 valid cols) -> 3 valid
    // Out(1,1): inH in [1,2,3] (1 valid row), inW in [2,3,4] (1 valid col) -> 1 valid
    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(
        x, y, {1, 0}, {2, 2}, {2, 2}, {3, 3}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD, &index);
    expectTensorValues(y, {0.0f, 0.0f, 0.0f, 0.0f});
    expectTensorValues(index, {-1.0f, -1.0f, -1.0f, -1.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(x,
                                                                     y,
                                                                     {1, 0},
                                                                     {2, 2},
                                                                     {2, 2},
                                                                     {3, 3},
                                                                     ResampleMode::MAXPOOL,
                                                                     PaddingMode::NEG_INF_PAD,
                                                                     &index);
    expectTensorValues(y, {-1.0f, -1.0f, -3.0f, -6.0f});
    expectTensorValues(index, {2.0f, 2.0f, 3.0f, 5.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(x,
                                                            y,
                                                            {1, 0},
                                                            {2, 2},
                                                            {2, 2},
                                                            {3, 3},
                                                            ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                                            PaddingMode::ZERO_PAD);
    expectTensorValues(y, {-21.0f / 6.0f, -7.0f / 2.0f, -14.0f / 3.0f, -6.0f});

    CpuFpReferenceResampleFwd::forward<float, float, float>(x,
                                                            y,
                                                            {1, 0},
                                                            {2, 2},
                                                            {2, 2},
                                                            {3, 3},
                                                            ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                            PaddingMode::ZERO_PAD);
    expectTensorValues(y, {-21.0f / 9.0f, -7.0f / 9.0f, -14.0f / 9.0f, -6.0f / 9.0f});
}

TEST(TestCpuFpReferenceResampleFwd, RejectsUnsupportedRanks)
{
    const Tensor<float> x2D({1, 2});
    Tensor<float> y2D({1, 2});

    EXPECT_THROW((CpuFpReferenceResampleFwd::forward<float, float, float>(
                     x2D, y2D, {}, {}, {}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD)),
                 std::runtime_error);

    const Tensor<float> x6D({1, 2, 3, 3, 3, 3});
    Tensor<float> y6D({1, 2, 2, 2, 2, 2});

    EXPECT_THROW((CpuFpReferenceResampleFwd::forward<float, float, float>(x6D,
                                                                          y6D,
                                                                          {0, 0, 0, 0},
                                                                          {1, 1, 1, 1},
                                                                          {2, 2, 2, 2},
                                                                          ResampleMode::MAXPOOL,
                                                                          PaddingMode::ZERO_PAD)),
                 std::runtime_error);

    const Tensor<float> x4D({1, 2, 3, 3});
    Tensor<float> y3D({1, 2, 2});

    EXPECT_THROW(
        (CpuFpReferenceResampleFwd::forward<float, float, float>(
            x4D, y3D, {0, 0}, {1, 1}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD)),
        std::runtime_error);
}

TEST(TestCpuFpReferenceResampleFwd, RejectsInvalidPostPaddingAndShape)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> x5({1, 1, 5, 5});
    Tensor<float> y({1, 1, 2, 2});

    // postPadding >= window
    EXPECT_THROW(
        (CpuFpReferenceResampleFwd::forward<float, float, float>(
            x, y, {0, 0}, {2, 0}, {2, 2}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD)),
        std::runtime_error);

    // Output shape does not match postPadding:
    // (5 + 0 + 1 - 2) / 2 + 1 = 3 != 2 (whereas post={0,0} gives 2)
    EXPECT_THROW(
        (CpuFpReferenceResampleFwd::forward<float, float, float>(
            x5, y, {0, 0}, {1, 1}, {2, 2}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD)),
        std::runtime_error);
}
