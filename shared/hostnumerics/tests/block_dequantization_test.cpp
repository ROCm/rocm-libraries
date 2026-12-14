// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/block_dequantization.hpp>

#include "test_support.hpp"

namespace roc::hostnumerics {
namespace {
using test::truncateAndWrap;

// Tutorial. Decode unsigned four-bit weights that share one zero point and a scale per block.
TEST(BlockDequantizationTutorial, DecodesUnsignedNibblesWithAZeroPoint) {
    // Codes [0, 7, 15] pack two per byte, low nibble first. The unused high nibble is zero.
    const std::array codes{std::byte{0x70}, std::byte{0x0f}};
    const auto data = Tensor::copyEncodedBackingStorage(
        ScalarType::UInt4, Layout::contiguousLastDimensionFastest({1, 3}), codes);
    // Block size 2 along axis 1 gives two blocks, the second partial: [0, 7] and [15].
    const std::array scaleValues{2.0f, 0.5f};
    const auto scales = Tensor::copyNativeStorage(Layout::contiguousLastDimensionFastest({1, 2}),
                                                  std::span<const float>(scaleValues));
    const std::array zeroCode{std::byte{0x08}};
    const auto zero =
        Tensor::copyEncodedBackingStorage(ScalarType::UInt4, Layout(Shape{}, {}, 0), zeroCode);

    const auto result = dequantizeBlocks(data, scales, 1, 2, ScalarType::Float16, zero);
    // (0 - 8) * 2, (7 - 8) * 2 and (15 - 8) * 0.5, each exact in Float16.
    const std::array expected{-16.0f, -2.0f, 3.5f};
    for (size_t col = 0; col < 3; ++col)
        EXPECT_EQ(result.loadAs<float>({0, col}, truncateAndWrap), expected[col]);
}

TEST(BlockDequantization, ReadsStridedCodesScalesAndBroadcastZeroPoints) {
    const std::array codes{std::byte{0x0f}, std::byte{0x1a}, std::byte{0x78}, std::byte{0x97},
                           std::byte{0xf3}};
    const auto data =
        Tensor::copyEncodedBackingStorage(ScalarType::UInt4, Layout({2, 5}, {-1, 2}, 1), codes);
    const std::array scaleValues{4.0f, 2.0f, 1.0f, 2.0f, 0.5f, -1.0f};
    const auto scales =
        Tensor::copyNativeStorage(Layout({2, 3}, {3, -1}, 2), std::span<const float>(scaleValues));
    const std::array zeroCodes{std::byte{0x81}};
    const auto zeros = Tensor::copyEncodedBackingStorage(
        ScalarType::UInt4, Layout::contiguousLastDimensionFastest({2, 1}), zeroCodes);

    const auto result = dequantizeBlocks(data, scales, 1, 2, ScalarType::Float32, zeros);
    ASSERT_EQ(result.layout(), Layout::contiguousFirstDimensionFastest({2, 5}));
    const std::array expected{-1.0f, 0.0f, 12.0f, 16.0f, 56.0f, -7.0f, -2.0f, 0.0f, -0.5f, -10.0f};
    for (size_t row = 0; row < 2; ++row)
        for (size_t col = 0; col < 5; ++col)
            EXPECT_EQ(result.loadAs<float>({row, col}, truncateAndWrap), expected[5 * row + col]);
}

TEST(BlockDequantization, RoundsOnceAtTheOutput) {
    Tensor data(ScalarType::Int4, Shape{1, 1});
    data.storeFrom({0, 0}, 3, truncateAndWrap);
    const auto scales = Tensor(1.0f + 0x1p-10f).broadcastTo({1, 1});
    const auto value = [&](ScalarType outputType) {
        return dequantizeBlocks(data, scales, 0, 32, outputType)
            .loadAs<float>({0, 0}, truncateAndWrap);
    };
    EXPECT_EQ(value(ScalarType::Float32), 3.0f + 3 * 0x1p-10f);
    EXPECT_EQ(value(ScalarType::Float16), 3.0f + 0x1p-8f);
    EXPECT_EQ(value(ScalarType::BFloat16), 3.0f);
}

TEST(BlockDequantization, DecodesPartialColumnBlocksAcrossUnevenChunks) {
    constexpr size_t rows = 131;
    constexpr size_t columns = 65;
    constexpr size_t blockSize = 8;
    constexpr size_t blocks = 17;
    const auto data = Tensor(int8_t{3}).broadcastTo({rows, columns});
    std::array<float, blocks * columns> scaleValues;
    for (size_t i = 0; i < scaleValues.size(); ++i) scaleValues[i] = static_cast<float>(i + 1);
    const auto scales =
        Tensor::copyNativeStorage(Layout::contiguousFirstDimensionFastest({blocks, columns}),
                                  std::span<const float>(scaleValues));

    // The 1105 blocks split unevenly between two workers on an OpenMP team.
    const auto result = dequantizeBlocks(data, scales, 0, blockSize, ScalarType::Float32);
    for (size_t col = 0; col < columns; ++col)
        for (size_t row = 0; row < rows; ++row)
            EXPECT_EQ(result.loadAs<float>({row, col}, truncateAndWrap),
                      3.0f * scaleValues[col * blocks + row / blockSize]);
}

TEST(BlockDequantization, ValidatesEmptyMatricesAndMetadata) {
    const Tensor data(ScalarType::Int4, Shape{0, 3});
    const Tensor scales(ScalarType::Float32, Shape{0, 3});
    constexpr auto output = ScalarType::Float16;
    EXPECT_EQ(dequantizeBlocks(data, scales, 0, 32, output).elementCount(), 0u);
    EXPECT_THROW((void)dequantizeBlocks(data, scales, 2, 32, output), std::runtime_error);
    EXPECT_THROW((void)dequantizeBlocks(data, scales, 0, 0, output), std::runtime_error);
    EXPECT_THROW((void)dequantizeBlocks(data, scales, 1, 32, output), std::runtime_error);
    EXPECT_THROW((void)dequantizeBlocks(data, scales, 0, 32, ScalarType::Int4), std::runtime_error);
    EXPECT_THROW((void)dequantizeBlocks(data, scales, 0, 32, output, Tensor(8)),
                 std::runtime_error);
    EXPECT_THROW(
        (void)dequantizeBlocks(data, scales, 0, 32, output, Tensor(ScalarType::Int4, Shape{4})),
        std::runtime_error);
}
}  // namespace
}  // namespace roc::hostnumerics
