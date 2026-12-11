// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "_tensor_core_test_support.hpp"

TEST(TensorCore, LayoutBasics) {
    tensor_core_test::testLayoutBasics();
}

TEST(TensorCore, TensorBasicsAndBroadcasting) {
    tensor_core_test::testTensorBasicsAndBroadcasting();
}

TEST(TensorCore, TensorStorageOwnership) {
    tensor_core_test::testTensorStorageOwnership();
}

TEST(TensorCore, TensorTransformations) {
    tensor_core_test::testTensorTransformations();
}

TEST(TensorCore, TensorEncodedCopies) {
    tensor_core_test::testTensorEncodedCopies();
}

TEST(TensorCore, TensorLayoutsAndBounds) {
    tensor_core_test::testTensorLayoutsAndBounds();
}

TEST(TensorCore, TensorConversions) {
    tensor_core_test::testTensorConversions();
}

TEST(TensorCore, CopiesOverlappingPackedBroadcastSource) {
    using namespace roc::hostnumerics;
    const std::array<uint8_t, 4> encoded{0x21, 0x43, 0x65, 0xa7};
    const Shape shape{2, 3};
    const Tensor dense = Tensor::copyEncodedBackingStorage(
        ScalarType::Int4, Layout::contiguousLastDimensionFastest(shape),
        std::as_bytes(std::span(encoded)));
    const Tensor repeated = dense.shareStorageWithLayout(Layout(shape, {0, 1}, 1));
    const auto storage = dense.rawEncodedBackingStorage();

    // Each source row reads 2, 3, 4. The first destination row overwrites
    // source nibbles that the second row still needs.
    dense.copyLogicalElementsFrom(repeated);
    const std::array<uint8_t, 4> denseExpected{0x32, 0x24, 0x43, 0xa7};
    EXPECT_TRUE(std::ranges::equal(storage, std::as_bytes(std::span(denseExpected))));

    // The shared source now repeats 3, 4, 2. The shifted write preserves the
    // low nibble in its first byte and the trailing padding.
    repeated.copyLogicalElementsToEncodedStorage(storage.subspan(1));
    const std::array<uint8_t, 4> shiftedExpected{0x32, 0x34, 0x24, 0xa7};
    EXPECT_TRUE(std::ranges::equal(storage, std::as_bytes(std::span(shiftedExpected))));
}
