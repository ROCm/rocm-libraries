// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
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

TEST(TwoOfFourMetadata, RejectsInvalidDestinationsAndLateInvalidPairsBeforeWriting) {
    const std::array<uint8_t, 6> positions{0, 2, 1, 3, 0, 1};
    const auto indices = Tensor::copyNativeValues<uint8_t>(Shape{6}, positions);
    const auto aliased = indices.shareStorageWithLayout(Layout(Shape{2}, {1}, 0));
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, aliased, 0), std::runtime_error);
    const Tensor repeated(ScalarType::UInt8, Layout(Shape{2}, {0}, 0));
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, repeated, 0), std::runtime_error);
    EXPECT_EQ(repeated.rawEncodedBackingStorage()[0], std::byte{0});

    indices.rawEncodedBackingStorage()[5] = std::byte{0};
    const Tensor output(ScalarType::UInt8, Shape{2});
    EXPECT_THROW(encodeTwoOfFourMetadataInto(indices, output, 0), std::runtime_error);
    EXPECT_EQ(output.rawEncodedBackingStorage()[0], std::byte{0});
}
}  // namespace
}  // namespace roc::hostnumerics
