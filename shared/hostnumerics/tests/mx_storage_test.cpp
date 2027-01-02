// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>

#include <roc/hostnumerics/block_dequantization.hpp>
#include <roc/hostnumerics/mx.hpp>

#include "test_support.hpp"

namespace roc::hostnumerics {
namespace {
using test::truncateAndWrap;

// Exercise the public decoder in the native, installed and embedded test builds.
TEST(BlockDequantization, DecodesOneBlock) {
    Tensor data(ScalarType::UInt4, Shape{1, 1});
    data.storeFrom({0, 0}, 3, truncateAndWrap);
    const auto scales = Tensor(2.0f).broadcastTo({1, 1});
    const auto decoded = dequantizeBlocks(data, scales, 1, 1, ScalarType::Float32);
    EXPECT_EQ(decoded.loadAs<float>({0, 0}, truncateAndWrap), 6.0f);
}

// Tutorial. Quantize source values with a supplied scale. The stored code is
// for 2 / 2 = 1, including in the partial block. Decoding restores the input.
TEST(MxTutorial, QuantizesUsingSuppliedScales) {
    const auto values = GenerationRecipe::realOnly(GenerationRecipe::constant(2), 0);
    const auto mx = generateMx(Shape{3, 1}, values, Permutation{1, 0},
                               {.dataType = ScalarType::Float4E2M1,
                                .scaleType = ScalarType::E8M0,
                                .leadingDimension = std::nullopt,
                                .blockAxis = 0,
                                .blockSize = 2,
                                .scale = Tensor(2.0f)});
    EXPECT_EQ(mx.data.loadAs<float>({2, 0}, truncateAndWrap), 1.0f);
    EXPECT_EQ(mx.scales.loadAs<float>({0, 1}, truncateAndWrap), 2.0f);
    EXPECT_EQ(mx.dequantize().loadAs<float>({2, 0}, truncateAndWrap), 2.0f);
}

// Tutorial. Fill the packed operand and its block scales independently.
TEST(MxTutorial, SuppliesEncodedValuesAndScales) {
    auto mx = MxTensor::allocate(Shape{3, 2}, ScalarType::Float4E2M1, ScalarType::E8M0, 5, 0, 2);
    // Two columns of five nibbles, including the padding at the end of the second.
    ASSERT_EQ(mx.data.rawEncodedBackingStorage().size(), 5u);
    ASSERT_EQ(mx.scales.shape(), (Shape{2, 2}));
    EXPECT_TRUE(std::ranges::all_of(mx.data.rawEncodedBackingStorage(),
                                    [](std::byte value) { return value == std::byte{}; }));
    EXPECT_TRUE(std::ranges::all_of(mx.scales.rawEncodedBackingStorage(),
                                    [](std::byte value) { return value == std::byte{}; }));
    mx.data.storeFrom({2, 1}, 3.0f, truncateAndWrap);
    mx.scales.storeFrom({1, 1}, 0.5f, truncateAndWrap);
    EXPECT_EQ(mx.data.loadAs<float>({2, 1}, truncateAndWrap), 3.0f);
    EXPECT_EQ(mx.scales.loadAs<float>({1, 1}, truncateAndWrap), 0.5f);
}

TEST(MxStorage, BothBlockAxesAndLeadingDimensions) {
    const auto allocate = [](size_t axis, std::optional<ptrdiff_t> ld) {
        return MxTensor::allocate({5, 3}, ScalarType::Float4E2M1, ScalarType::E8M0, ld, axis, 2);
    };
    EXPECT_EQ(allocate(0, std::nullopt).scales.shape(), (Shape{3, 3}));
    EXPECT_EQ(allocate(1, 7).scales.shape(), (Shape{2, 5}));
    EXPECT_EQ(allocate(1, 7).data.rawEncodedBackingStorage().size(), 11u);
    EXPECT_EQ(allocate(0, std::nullopt).data.layout(), (Layout({5, 3}, {1, 5}, 0)));
    EXPECT_THROW((void)allocate(0, std::numeric_limits<ptrdiff_t>::max()), std::runtime_error);
    EXPECT_THROW((void)allocate(0, 4), std::runtime_error);
    EXPECT_THROW((void)allocate(2, {}), std::runtime_error);
    EXPECT_THROW(
        (void)MxTensor::allocate({5, 3}, ScalarType::Float6E2M3, ScalarType::E5M3, {}, 0, 2),
        std::runtime_error);
    EXPECT_THROW(
        (void)MxTensor::allocate({5, 3}, ScalarType::Float4E2M1, ScalarType::E8M0, {}, 0, 0),
        std::runtime_error);
    EXPECT_THROW((void)MxTensor::allocate({5, 3}, ScalarType::Float32, ScalarType::E8M0, {}, 0, 2),
                 std::runtime_error);
}
}  // namespace
}  // namespace roc::hostnumerics
