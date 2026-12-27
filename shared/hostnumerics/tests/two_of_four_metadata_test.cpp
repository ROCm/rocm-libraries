// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/two_of_four_metadata.hpp>

namespace roc::hostnumerics {
namespace {
TEST(TwoOfFourMetadata, WritesOnlyLogicalBytesInReversedOutput) {
    const std::array<uint8_t, 6> positions{0, 2, 1, 3, 0, 1};
    const auto indices = Tensor::copyNativeValues<uint8_t>(Shape{6}, positions);
    const std::array<uint8_t, 3> initial{0xff, 0xaa, 0xff};
    const auto output = Tensor::copyNativeStorage<uint8_t>(Layout(Shape{2}, {-2}, 2), initial);
    encodeTwoOfFourMetadataInto(indices, output, 0);
    const auto bytes = output.rawEncodedBackingStorage();
    EXPECT_EQ(bytes[0], std::byte{0x04});
    EXPECT_EQ(bytes[1], std::byte{0xaa});
    EXPECT_EQ(bytes[2], std::byte{0xd8});
}

TEST(TwoOfFourMetadata, RejectsInvalidDestinationsBeforeWriting) {
    const std::array<uint8_t, 6> positions{0, 2, 1, 3, 0, 1};
    const auto indices = Tensor::copyNativeValues<uint8_t>(Shape{6}, positions);
    const auto aliased = indices.shareStorageWithLayout(Layout(Shape{2}, {1}, 0));
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, aliased, 0), std::runtime_error);
    EXPECT_TRUE(std::ranges::equal(aliased.rawEncodedBackingStorage(),
                                   std::as_bytes(std::span{positions})));

    const std::array<uint8_t, 1> initial{0x7f};
    const auto repeated = Tensor::copyNativeStorage<uint8_t>(Layout(Shape{2}, {0}, 0), initial);
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, repeated, 0), std::runtime_error);
    EXPECT_TRUE(
        std::ranges::equal(repeated.rawEncodedBackingStorage(), std::as_bytes(std::span{initial})));
}

TEST(TwoOfFourMetadata, RejectsLateInvalidPairBeforeWriting) {
    const std::array<uint8_t, 6> positions{0, 2, 1, 3, 0, 0};
    const auto indices = Tensor::copyNativeValues<uint8_t>(Shape{6}, positions);
    const std::array<uint8_t, 3> initial{0x12, 0x34, 0x56};
    const auto output = Tensor::copyNativeStorage<uint8_t>(Layout(Shape{2}, {-2}, 2), initial);
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, output, 0), std::runtime_error);
    EXPECT_TRUE(
        std::ranges::equal(output.rawEncodedBackingStorage(), std::as_bytes(std::span{initial})));
}
}  // namespace
}  // namespace roc::hostnumerics
