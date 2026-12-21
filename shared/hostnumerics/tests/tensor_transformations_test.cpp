// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/tensor.hpp>

#include "_tensor_core_test_support.hpp"

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace tensor_core_test {
void testTensorTransformations() {
    using namespace roc::hostnumerics;
    Tensor reshapeSource(ScalarType::Int32, Shape{2, 3});
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 3; ++column)
            reshapeSource.storeFrom({row, column}, static_cast<int32_t>(row * 3 + column),
                                    truncateAndWrap);
    Tensor reshaped = reshapeSource.reshapeSharingStorage(Shape{3, 2});
    require(
        reshaped.shape() == Shape{3, 2} && reshaped.loadAs<int32_t>({1, 1}, truncateAndWrap) == 3,
        "Tensor reshape changed logical linear order.");
    reshaped.storeFrom({2, 1}, 19, truncateAndWrap);
    require(reshapeSource.loadAs<int32_t>({1, 2}, truncateAndWrap) == 19,
            "Tensor reshape did not return a shallow alias.");
    requireError([&] { (void)reshapeSource.reshapeSharingStorage(Shape{7}); },
                 "Tensor reshape accepted a different element count.");

    Tensor packedPaddingSource(ScalarType::Int4, Shape{3});
    packedPaddingSource.storeFrom({0}, -8, truncateAndWrap);
    packedPaddingSource.storeFrom({1}, -3, truncateAndWrap);
    packedPaddingSource.storeFrom({2}, 7, truncateAndWrap);
    const Tensor packedPadded = packedPaddingSource.copyWithZeroPadding(Shape{5});
    require(packedPadded.shape() == Shape{5} &&
                packedPadded.rawEncodedBackingStorage().size() == 3 &&
                packedPadded.loadAs<int32_t>({0}, truncateAndWrap) == -8 &&
                packedPadded.loadAs<int32_t>({1}, truncateAndWrap) == -3 &&
                packedPadded.loadAs<int32_t>({2}, truncateAndWrap) == 7 &&
                packedPadded.loadAs<int32_t>({3}, truncateAndWrap) == 0 &&
                packedPadded.loadAs<int32_t>({4}, truncateAndWrap) == 0,
            "Tensor padding did not preserve packed values and zero-fill new elements.");
    requireError([&] { (void)packedPaddingSource.copyWithZeroPadding(Shape{2}); },
                 "Tensor padding accepted a shrinking shape.");
    requireError([&] { (void)packedPaddingSource.copyWithZeroPadding(Shape{3, 1}); },
                 "Tensor padding accepted a different rank.");

    Tensor permutationSource(ScalarType::Float6E3M2, Shape{2, 3});
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 3; ++column)
            permutationSource.storeFrom({row, column}, static_cast<int32_t>(3 * row + column),
                                        truncateAndWrap);
    const Tensor permutationResult =
        permutationSource.copyWithPermutedDimensions(Permutation{1, 0});
    require(permutationResult.shape() == Shape{3, 2} &&
                permutationResult.rawEncodedBackingStorage().size() == 5,
            "Tensor permutation produced the wrong packed output geometry.");
    for (size_t row = 0; row < 2; ++row)
        for (size_t column = 0; column < 3; ++column)
            require(permutationResult.loadAs<float>({column, row}, truncateAndWrap) ==
                        permutationSource.loadAs<float>({row, column}, truncateAndWrap),
                    "Tensor permutation changed a packed value.");
    requireError([&] { (void)permutationSource.copyWithPermutedDimensions(Permutation{0}); },
                 "Tensor permutation accepted the wrong rank.");
}
}  // namespace tensor_core_test

TEST(TensorCore, PaddingLeavesPackedRowEndsAndTailBitsZero) {
    using namespace roc::hostnumerics;
    const std::array<uint8_t, 4> bytes{0x10, 0x32, 0x54, 0x76};
    const Tensor source = Tensor::copyEncodedBackingStorage(
        ScalarType::Int4, Layout(Shape{2, 3}, {-4, 1}, 5), std::as_bytes(std::span(bytes)));

    const Tensor padded = source.copyWithZeroPadding(Shape{3, 5});
    const std::array<uint8_t, 8> expected{0x65, 0x07, 0x10, 0x32, 0, 0, 0, 0};
    EXPECT_TRUE(
        std::ranges::equal(padded.rawEncodedBackingStorage(), std::as_bytes(std::span(expected))));
}

TEST(TensorCore, PermutationCyclesReversedAndBroadcastAxes) {
    using namespace roc::hostnumerics;
    const std::array<uint8_t, 4> bytes{0x10, 0x32, 0x54, 0x76};
    const Tensor source = Tensor::copyEncodedBackingStorage(
        ScalarType::Int4, Layout(Shape{2, 2, 3}, {0, -4, 1}, 5), std::as_bytes(std::span(bytes)));

    const Tensor permuted = source.copyWithPermutedDimensions(Permutation{2, 0, 1});
    EXPECT_EQ(permuted.shape(), (Shape{3, 2, 2}));
    const Tensor view = source.permute(Permutation{2, 0, 1}).select(2, 1);
    EXPECT_EQ(view.layout(), Layout(Shape{3, 2}, {1, 0}, 1));
    view.storeFrom({0, 1}, -1, truncateAndWrap);
    EXPECT_EQ(source.loadAs<int>({0, 1, 0}, truncateAndWrap), -1);
    const std::array<uint8_t, 6> expected{0x15, 0x15, 0x26, 0x26, 0x37, 0x37};
    EXPECT_TRUE(std::ranges::equal(permuted.rawEncodedBackingStorage(),
                                   std::as_bytes(std::span(expected))));
}

TEST(TensorCore, SelectChecksBoundsAndPreservesEmptyOffsets) {
    using namespace roc::hostnumerics;
    const auto minimum = std::numeric_limits<ptrdiff_t>::min();
    const Tensor empty(ScalarType::Int8, Layout(Shape{0, 3}, {5, minimum}, minimum));
    EXPECT_EQ(empty.select(1, 2).layout(), Layout(Shape{0}, {5}, minimum));
    EXPECT_THROW(empty.select(0, 0), std::runtime_error);
    EXPECT_THROW(empty.select(1, 3), std::runtime_error);
    EXPECT_THROW(empty.select(2, 0), std::runtime_error);

    const Tensor scalar = Tensor(7.0f).expandDims(0).select(0, 0);
    EXPECT_EQ(scalar.shape(), Shape{});
    EXPECT_EQ(scalar.item<float>(truncateAndWrap), 7.0f);
    EXPECT_THROW(scalar.select(0, 0), std::runtime_error);
}

TEST(TensorCore, SelectedPermutedViewKeepsExternalStorageAlive) {
    using namespace roc::hostnumerics;
    auto owner = std::make_shared<std::array<int32_t, 6>>(std::array<int32_t, 6>{0, 1, 2, 3, 4, 5});
    const std::weak_ptr<void> lifetime = owner;
    std::optional<Tensor> column;
    {
        const Tensor source = Tensor::shareExternalMutableBackingStorage(
            ScalarType::Int32, Layout::contiguousLastDimensionFastest(Shape{2, 3}), owner,
            std::as_writable_bytes(std::span(*owner)));
        owner.reset();
        column = source.permute(Permutation{1, 0}).select(0, 2);
    }
    ASSERT_FALSE(lifetime.expired());
    EXPECT_EQ(column->loadAs<int>({0}, truncateAndWrap), 2);
    EXPECT_EQ(column->loadAs<int>({1}, truncateAndWrap), 5);
    column.reset();
    EXPECT_TRUE(lifetime.expired());
}

TEST(TensorCore, ReshapeSharesPackedSubspanWithSingletonAxis) {
    using namespace roc::hostnumerics;
    const std::array<uint8_t, 4> bytes{0x10, 0x32, 0x54, 0x76};
    const Tensor source = Tensor::copyEncodedBackingStorage(
        ScalarType::Int4, Layout::contiguousLastDimensionFastest(Shape{8}),
        std::as_bytes(std::span(bytes)));
    const Tensor subspan = source.shareStorageWithLayout(Layout(Shape{2, 3}, {3, 1}, 1));
    const Tensor reshaped = subspan.expandDims(1).reshapeSharingStorage(Shape{3, 2});

    EXPECT_EQ(reshaped.layout(), Layout(Shape{3, 2}, {2, 1}, 1));
    EXPECT_EQ(reshaped.loadAs<int>({1, 0}, truncateAndWrap), 3);
    reshaped.storeFrom({0, 0}, 7, truncateAndWrap);
    reshaped.storeFrom({2, 1}, -1, truncateAndWrap);
    const std::array<uint8_t, 4> expected{0x70, 0x32, 0x54, 0x7f};
    EXPECT_TRUE(
        std::ranges::equal(source.rawEncodedBackingStorage(), std::as_bytes(std::span(expected))));
}

TEST(TensorCore, ReshapePreservesScalarAndEmptyOffsets) {
    using namespace roc::hostnumerics;
    const auto minimum = std::numeric_limits<ptrdiff_t>::min();
    const Tensor singleton(ScalarType::Int8, Layout(Shape{1}, {minimum}, 2));
    const Tensor scalar = singleton.reshapeSharingStorage(Shape{});
    scalar.storeFrom({}, -4, truncateAndWrap);
    EXPECT_EQ(singleton.loadAs<int>({0}, truncateAndWrap), -4);
    EXPECT_EQ(scalar.reshapeSharingStorage(Shape{1, 1}).layout(), Layout(Shape{1, 1}, {1, 1}, 2));

    const Tensor empty(ScalarType::Int8, Layout(Shape{0, 3}, {5, -2}, minimum));
    EXPECT_EQ(empty.reshapeSharingStorage(Shape{2, 0}).layout(),
              Layout(Shape{2, 0}, {0, 1}, minimum));
    const auto maximum = static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());
    EXPECT_THROW(empty.reshapeSharingStorage(Shape{0, maximum, 2}), std::runtime_error);
}

TEST(TensorCore, ReshapeRequiresIncreasingLastDimensionFastestOrder) {
    using namespace roc::hostnumerics;
    const Tensor source(ScalarType::Int8, Shape{6});
    const auto flatten = [&](Layout layout) {
        return source.shareStorageWithLayout(std::move(layout)).reshapeSharingStorage(Shape{6});
    };
    EXPECT_THROW(flatten(Layout(Shape{2, 3}, {1, 2}, 0)), std::runtime_error);
    EXPECT_THROW(flatten(Layout(Shape{2, 3}, {-3, -1}, 5)), std::runtime_error);
    EXPECT_THROW(flatten(Layout(Shape{2, 3}, {0, 1}, 0)), std::runtime_error);
}
