// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <roc/hostnumerics/tensor.hpp>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace {
using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireError;

TEST(TensorCore, TensorEncodedCopies) {
    using namespace roc::hostnumerics;
    Tensor packedCopySource(ScalarType::Int4, Shape{4});
    packedCopySource.storeFrom({0}, -8, truncateAndWrap);
    packedCopySource.storeFrom({1}, -3, truncateAndWrap);
    packedCopySource.storeFrom({2}, 2, truncateAndWrap);
    packedCopySource.storeFrom({3}, 7, truncateAndWrap);
    std::array<std::byte, 2> packedCopyBytes{
        static_cast<std::byte>(0x11),
        static_cast<std::byte>(0x11),
    };
    packedCopySource.copySelectedElementsToEncodedStorage(packedCopyBytes, IndexRange(1, 4, 2),
                                                          Permutation{0});
    const Tensor selectedPackedCopy = Tensor::copyEncodedBackingStorage(
        ScalarType::Int4, Layout::contiguousLastDimensionFastest(Shape{4}),
        std::span<std::byte>(packedCopyBytes.data(), packedCopyBytes.size()));
    require(selectedPackedCopy.loadAs<int32_t>({0}, truncateAndWrap) == 1 &&
                selectedPackedCopy.loadAs<int32_t>({1}, truncateAndWrap) == -3 &&
                selectedPackedCopy.loadAs<int32_t>({2}, truncateAndWrap) == 1 &&
                selectedPackedCopy.loadAs<int32_t>({3}, truncateAndWrap) == 7,
            "Selected Tensor copy-to changed unselected packed elements.");

    std::array<std::byte, 2> fullPackedCopy{};
    packedCopySource.copyLogicalElementsToEncodedStorage(fullPackedCopy);
    require(std::equal(fullPackedCopy.begin(), fullPackedCopy.end(),
                       packedCopySource.rawEncodedBackingStorage().begin()),
            "Full Tensor copy-to changed packed storage.");

    Tensor packedBoundarySource(ScalarType::Int4, Shape{2});
    packedBoundarySource.storeFrom({0}, 1, truncateAndWrap);
    packedBoundarySource.storeFrom({1}, 7, truncateAndWrap);
    const Tensor highNibble = packedBoundarySource.shareStorageWithLayout(Layout(Shape{1}, {1}, 1));
    std::array<std::byte, 1> packedBoundaryDestination{std::byte{0x02}};
    highNibble.copyLogicalElementsToEncodedStorage(packedBoundaryDestination);
    require(packedBoundaryDestination[0] == std::byte{0x72},
            "Packed Tensor copy-to changed bits outside the addressed layout.");

    const Layout offsetLayout(Shape{2}, {1}, 2);
    Tensor offsetCopySource(ScalarType::Int32, offsetLayout);
    std::fill(offsetCopySource.rawEncodedBackingStorage().begin(),
              offsetCopySource.rawEncodedBackingStorage().end(), static_cast<std::byte>(0x7f));
    offsetCopySource.storeFrom({0}, 3, truncateAndWrap);
    offsetCopySource.storeFrom({1}, 5, truncateAndWrap);
    std::array<std::byte, 4 * sizeof(int32_t)> offsetCopyDestination{};
    offsetCopySource.copyLogicalElementsToEncodedStorage(offsetCopyDestination);
    require(std::all_of(offsetCopyDestination.begin(),
                        offsetCopyDestination.begin() + 2 * sizeof(int32_t),
                        [](std::byte value) { return value == std::byte{0}; }),
            "Tensor copy-to changed storage before the layout's first element.");
    const Tensor offsetCopyResult = Tensor::copyEncodedBackingStorage(
        ScalarType::Int32, offsetLayout,
        std::span<std::byte>(offsetCopyDestination.data(), offsetCopyDestination.size()));
    require(offsetCopyResult.loadAs<int32_t>({0}, truncateAndWrap) == 3 &&
                offsetCopyResult.loadAs<int32_t>({1}, truncateAndWrap) == 5,
            "Tensor copy-to missed an offset layout value.");

    const Layout gappedLayout(Shape{2, 2}, {1, 3}, 1);
    Tensor gappedCopySource(ScalarType::Int32, gappedLayout);
    gappedCopySource.storeFrom({0, 0}, 2, truncateAndWrap);
    gappedCopySource.storeFrom({0, 1}, 3, truncateAndWrap);
    gappedCopySource.storeFrom({1, 0}, 5, truncateAndWrap);
    gappedCopySource.storeFrom({1, 1}, 7, truncateAndWrap);
    std::array<int32_t, 6> gappedDestination{-1, -1, -1, -1, -1, -1};
    gappedCopySource.copyLogicalElementsToEncodedStorage(
        std::as_writable_bytes(std::span(gappedDestination)));
    require(gappedDestination == std::array<int32_t, 6>{-1, 2, 5, -1, 3, 7},
            "Logical Tensor copy-to changed layout gaps.");

    std::array<std::byte, 1> undersizedCopyDestination{};
    requireError(
        [&] { packedCopySource.copyLogicalElementsToEncodedStorage(undersizedCopyDestination); },
        "Logical Tensor copy-to accepted undersized storage.");
    requireError(
        [&] {
            packedCopySource.copySelectedElementsToEncodedStorage(
                undersizedCopyDestination, IndexRange(1, 4, 2), Permutation{0});
        },
        "Selected Tensor copy-to accepted undersized storage.");

    const std::array<int32_t, 4> overlappingCopyOutValues{1, 2, 3, 4};
    Tensor overlappingCopyOut =
        Tensor::copyNativeStorage(std::span<const int32_t>(overlappingCopyOutValues));
    const Tensor overlappingCopyOutSource =
        overlappingCopyOut.shareStorageWithLayout(Layout(Shape{3}, {1}, 0));
    overlappingCopyOutSource.copyLogicalElementsToEncodedStorage(
        overlappingCopyOut.rawEncodedBackingStorage().subspan(sizeof(int32_t)));
    require(overlappingCopyOut.loadAs<int32_t>({0}, truncateAndWrap) == 1 &&
                overlappingCopyOut.loadAs<int32_t>({1}, truncateAndWrap) == 1 &&
                overlappingCopyOut.loadAs<int32_t>({2}, truncateAndWrap) == 2 &&
                overlappingCopyOut.loadAs<int32_t>({3}, truncateAndWrap) == 3,
            "Overlapping logical Tensor copy-out did not preserve source values.");

    overlappingCopyOut =
        Tensor::copyNativeStorage(std::span<const int32_t>(overlappingCopyOutValues));
    const Tensor overlappingSelectedCopyOutSource =
        overlappingCopyOut.shareStorageWithLayout(Layout(Shape{3}, {1}, 0));
    overlappingSelectedCopyOutSource.copySelectedElementsToEncodedStorage(
        overlappingCopyOut.rawEncodedBackingStorage().subspan(sizeof(int32_t)), IndexRange(0, 2, 1),
        Permutation{0});
    require(overlappingCopyOut.loadAs<int32_t>({0}, truncateAndWrap) == 1 &&
                overlappingCopyOut.loadAs<int32_t>({1}, truncateAndWrap) == 1 &&
                overlappingCopyOut.loadAs<int32_t>({2}, truncateAndWrap) == 2 &&
                overlappingCopyOut.loadAs<int32_t>({3}, truncateAndWrap) == 4,
            "Overlapping selected Tensor copy-out did not preserve source values.");

    std::vector<std::byte> overlappingPackedBytes{std::byte{0x21}, std::byte{0x43},
                                                  std::byte{0x65}};
    Tensor overlappingPackedCopyOut = Tensor::takeOwnershipOfEncodedBackingStorage(
        ScalarType::Int4, Layout::contiguousLastDimensionFastest(Shape{4}),
        std::move(overlappingPackedBytes));
    overlappingPackedCopyOut.copyLogicalElementsToEncodedStorage(
        overlappingPackedCopyOut.rawEncodedBackingStorage().subspan(1));
    require(overlappingPackedCopyOut.rawEncodedBackingStorage()[0] == std::byte{0x21} &&
                overlappingPackedCopyOut.rawEncodedBackingStorage()[1] == std::byte{0x21} &&
                overlappingPackedCopyOut.rawEncodedBackingStorage()[2] == std::byte{0x43},
            "Overlapping packed Tensor copy-out did not preserve source encodings.");

    Tensor orderedCopySource(ScalarType::Int32, Shape{2, 2});
    orderedCopySource.storeFrom({1, 0}, 7, truncateAndWrap);
    std::array<int32_t, 4> orderedCopyDestination{};
    orderedCopySource.copySelectedElementsToEncodedStorage(
        std::as_writable_bytes(std::span(orderedCopyDestination)), std::set<size_t>{1},
        Permutation{1, 0});
    require(orderedCopyDestination == std::array<int32_t, 4>{0, 0, 7, 0},
            "Selected Tensor copy-out ignored the requested logical index order.");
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
}  // namespace
