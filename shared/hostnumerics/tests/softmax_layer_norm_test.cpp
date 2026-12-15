// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <stdexcept>

#include <roc/hostnumerics/layer_norm.hpp>
#include <roc/hostnumerics/softmax.hpp>

#include "test_support.hpp"

namespace roc::hostnumerics {
namespace {
using test::truncateAndWrap;
constexpr auto fp32 = ScalarType::Float32;

TEST(Softmax, IgnoresUnusedStridesAndEmptyOuterDimensions) {
    const Tensor singleton(fp32, Layout(Shape{1}, {std::numeric_limits<ptrdiff_t>::min()}, 0));
    const auto result = referenceSoftmax(singleton, 0, fp32, fp32);
    EXPECT_EQ(result.loadAs<float>({0}, truncateAndWrap), 1);

    // Even a very long axis needs no temporary storage when there are no slices.
    const Tensor empty(fp32, Layout(Shape{std::numeric_limits<size_t>::max(), 0}, {1, 1}, 0));
    referenceSoftmaxInto(empty, empty, 0, fp32);
    EXPECT_THROW(referenceSoftmaxInto(empty, empty, 1, fp32), std::runtime_error);
}

TEST(Softmax, RejectsReversedAliasingButAllowsExactInPlaceUse) {
    const auto input = Tensor::copyNativeValues<float>(Shape{2}, std::array{1.0f, 2.0f});
    const auto reversed = input.shareStorageWithLayout(Layout(Shape{2}, {-1}, 1));
    EXPECT_THROW(referenceSoftmaxInto(input, reversed, 0, fp32), std::runtime_error);
    EXPECT_EQ(input.loadAs<float>({0}, truncateAndWrap), 1);
    EXPECT_EQ(input.loadAs<float>({1}, truncateAndWrap), 2);

    referenceSoftmaxInto(reversed, reversed, 0, fp32);
    EXPECT_NEAR(input.loadAs<float>({0}, truncateAndWrap), 0.26894142f, 1e-6f);
    EXPECT_NEAR(input.loadAs<float>({1}, truncateAndWrap), 0.73105858f, 1e-6f);
}

TEST(LayerNorm, WritesStridedStatisticsAndAffineOutputInPlace) {
    // Logical rows [3, 1] and [8, 4] both normalize to [1, -1].
    const auto input = Tensor::copyNativeStorage<float>(Layout(Shape{2, 2}, {3, -1}, 1),
                                                        std::array{1.0f, 3.0f, 99.0f, 4.0f, 8.0f});
    const Tensor mean(fp32, Layout(Shape{2}, {-2}, 2));
    const Tensor inverse(fp32, Layout(Shape{2}, {2}, 0));
    const LayerNormOptions options{
        .axis = 1,
        .accumulatorType = fp32,
        .gamma = Tensor::copyNativeValues<float>(Shape{2}, std::array{2.0f, 1.0f}),
        .beta = Tensor::copyNativeValues<float>(Shape{2}, std::array{0.5f, 0.25f}),
        .epsilon = 0,
    };
    referenceLayerNormInto(input, {.output = input, .mean = mean, .inverseVariance = inverse},
                           options);
    EXPECT_EQ(mean.loadAs<float>({0}, truncateAndWrap), 2);
    EXPECT_EQ(mean.loadAs<float>({1}, truncateAndWrap), 6);
    EXPECT_EQ(inverse.loadAs<float>({0}, truncateAndWrap), 1);
    EXPECT_EQ(inverse.loadAs<float>({1}, truncateAndWrap), 0.5f);
    for (size_t row = 0; row < 2; ++row) {
        EXPECT_EQ(input.loadAs<float>({row, 0}, truncateAndWrap), 2.5f);
        EXPECT_EQ(input.loadAs<float>({row, 1}, truncateAndWrap), -0.75f);
    }
}

TEST(LayerNorm, AllocatesOnlyRequestedStatistics) {
    const auto input = Tensor::copyNativeValues<float>(Shape{2}, std::array{1.0f, 3.0f});
    const LayerNormOptions options{.axis = 0, .accumulatorType = fp32, .epsilon = 0};
    const auto outputOnly = referenceLayerNorm(input, {.output = fp32}, options);
    EXPECT_FALSE(outputOnly.mean);
    EXPECT_FALSE(outputOnly.inverseVariance);
    const auto result = referenceLayerNorm(input, {.output = fp32, .mean = fp32}, options);
    ASSERT_TRUE(result.mean);
    EXPECT_EQ(result.mean->shape(), Shape{});
    EXPECT_EQ(result.mean->item<float>(truncateAndWrap), 2);
    EXPECT_FALSE(result.inverseVariance);
}

TEST(LayerNorm, RejectsOverlappingOutputsBeforeWriting) {
    const auto input = Tensor::copyNativeValues<float>(Shape{1, 2}, std::array{1.0f, 3.0f});
    const LayerNormOptions options{.axis = 1, .accumulatorType = fp32, .epsilon = 0};
    const auto reversed = input.shareStorageWithLayout(Layout(Shape{1, 2}, {2, -1}, 1));
    EXPECT_THROW(referenceLayerNormInto(input, {.output = reversed}, options), std::runtime_error);
    EXPECT_EQ(input.loadAs<float>({0, 0}, truncateAndWrap), 1);
    EXPECT_EQ(input.loadAs<float>({0, 1}, truncateAndWrap), 3);

    const Tensor output(fp32, input.shape());
    const Tensor stats(fp32, Shape{1});
    EXPECT_THROW(referenceLayerNormInto(
                     input, {.output = output, .mean = stats, .inverseVariance = stats}, options),
                 std::runtime_error);
    EXPECT_EQ(stats.loadAs<float>({0}, truncateAndWrap), 0);
    EXPECT_EQ(output.loadAs<float>({0, 0}, truncateAndWrap), 0);
}
}  // namespace
}  // namespace roc::hostnumerics
