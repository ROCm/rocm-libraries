// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace {
using roc::hostnumerics::test::require;
using roc::hostnumerics::test::requireError;

TEST(TensorStorage, MovingAHandleKeepsItsViewAlive) {
    using namespace roc::hostnumerics;
    static_assert(std::is_nothrow_copy_assignable_v<Tensor>);
    auto owner = std::make_shared<std::array<int32_t, 2>>(std::array<int32_t, 2>{11, 23});
    const std::weak_ptr<void> lifetime = owner;
    const Layout reversed(Shape{2}, {-1}, 1);
    Tensor source = Tensor::shareExternalMutableBackingStorage(
        ScalarType::Int32, reversed, owner, std::as_writable_bytes(std::span(*owner)));
    owner.reset();
    {
        Tensor moved(std::move(source));
        Tensor assigned(false);
        assigned = std::move(moved);
        EXPECT_EQ(assigned.loadAs<int>({0}, truncateAndWrap), 23);
        // Tensor keeps the source view usable after either form of move.
        // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
        EXPECT_EQ(moved.layout(), reversed);
    }
    ASSERT_FALSE(lifetime.expired());
    // NOLINTBEGIN(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    ASSERT_EQ(source.layout(), reversed);
    EXPECT_EQ(source.loadAs<int>({1}, truncateAndWrap), 11);
    // NOLINTEND(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST(TensorCore, TensorStorageOwnership) {
    using namespace roc::hostnumerics;
    Tensor tensor(ScalarType::Float32, Shape{2, 3});
    tensor.storeFrom({1, 2}, 7.0f, truncateAndWrap);
    Tensor broadcast(ScalarType::Float32, Layout(Shape{2, 2}, {0, 0}, 0));
    broadcast.storeFrom({0, 0}, 5.0f, truncateAndWrap);
    Tensor broadcastCopy = broadcast.copyConvertedTo(ScalarType::Float32, truncateAndWrap);
    broadcastCopy.storeFrom({0, 0}, 7.0f, truncateAndWrap);
    require(broadcast.loadAs<float>({1, 1}, truncateAndWrap) == 5.0f &&
                broadcastCopy.loadAs<float>({1, 1}, truncateAndWrap) == 7.0f,
            "Same-layout Tensor conversion rejected or aliased a broadcast layout.");

    Tensor copied = tensor;
    copied.storeFrom({1, 2}, 11.0f, truncateAndWrap);
    require(tensor.loadAs<float>({1, 2}, truncateAndWrap) == 11.0f,
            "Copying a tensor did not preserve shared-storage semantics.");
    Tensor cloned = tensor.deepCopy();
    cloned.storeFrom({1, 2}, 13.0f, truncateAndWrap);
    require(tensor.loadAs<float>({1, 2}, truncateAndWrap) == 11.0f &&
                cloned.loadAs<float>({1, 2}, truncateAndWrap) == 13.0f,
            "Tensor clone did not deep-copy storage.");

    auto externalOwner = std::make_shared<std::vector<std::byte>>(sizeof(float));
    std::weak_ptr<std::vector<std::byte>> externalLifetime = externalOwner;
    Tensor externallyShared = Tensor::shareExternalMutableBackingStorage(
        ScalarType::Float32, Layout::contiguousLastDimensionFastest(Shape{1}),
        std::shared_ptr<void>(externalOwner, nullptr), std::span<std::byte>(*externalOwner));
    externalOwner.reset();
    externallyShared.storeFrom({0}, 17.0f, truncateAndWrap);
    require(!externalLifetime.expired() &&
                externallyShared.loadAs<float>({0}, truncateAndWrap) == 17.0f,
            "Externally shared Tensor did not retain its lifetime anchor.");
    requireError(
        [&] {
            (void)Tensor::shareExternalMutableBackingStorage(
                ScalarType::Float32, Layout::contiguousLastDimensionFastest(Shape{1}), {},
                externallyShared.rawEncodedBackingStorage());
        },
        "Externally shared Tensor accepted nonempty storage without a lifetime anchor.");

    const std::shared_ptr<void> ownerless(std::shared_ptr<void>{},
                                          externallyShared.rawEncodedBackingStorage().data());
    EXPECT_THROW(Tensor::shareExternalMutableBackingStorage(
                     ScalarType::Float32, externallyShared.layout(), ownerless,
                     externallyShared.rawEncodedBackingStorage()),
                 std::runtime_error);

    std::vector<std::byte> paddedBackingStorage(2 * sizeof(float), std::byte{0x5a});
    Tensor paddedBacking = Tensor::takeOwnershipOfEncodedBackingStorage(
        ScalarType::Float32, Layout::contiguousLastDimensionFastest(Shape{1}),
        std::move(paddedBackingStorage));
    Tensor paddedBackingCopy = paddedBacking.deepCopy();
    require(paddedBacking.rawEncodedBackingStorage().size() == 2 * sizeof(float) &&
                paddedBackingCopy.rawEncodedBackingStorage().size() == 2 * sizeof(float) &&
                std::ranges::equal(paddedBacking.rawEncodedBackingStorage(),
                                   paddedBackingCopy.rawEncodedBackingStorage()),
            "Tensor deep copy did not preserve complete backing storage.");

    const std::array<int, 4> overlappingValues{1, 2, 3, 4};
    Tensor overlappingCopy = Tensor::copyValuesWithConversion(
        ScalarType::Int32, Shape{4}, std::span<const int>(overlappingValues), truncateAndWrap);
    Tensor overlappingSource = overlappingCopy.shareStorageWithLayout(Layout(Shape{3}, {1}, 0));
    Tensor overlappingDestination =
        overlappingCopy.shareStorageWithLayout(Layout(Shape{3}, {1}, 1));
    overlappingDestination.copyLogicalElementsFrom(overlappingSource);
    require(overlappingCopy.loadAs<int>({0}, truncateAndWrap) == 1 &&
                overlappingCopy.loadAs<int>({1}, truncateAndWrap) == 1 &&
                overlappingCopy.loadAs<int>({2}, truncateAndWrap) == 2 &&
                overlappingCopy.loadAs<int>({3}, truncateAndWrap) == 3,
            "Overlapping Tensor copy did not preserve source values.");

    Tensor collidingCopySource = Tensor::copyValuesWithConversion(
        ScalarType::Int32, Shape{2}, std::span<const int>(overlappingValues).first(2),
        truncateAndWrap);
    Tensor collidingCopyDestination(ScalarType::Int32, Layout(Shape{2}, {0}, 0));
    requireError([&] { collidingCopyDestination.copyLogicalElementsFrom(collidingCopySource); },
                 "Tensor copy accepted a destination with colliding logical element offsets.");
}

TEST(TensorCore, TensorLayoutsAndBounds) {
    using namespace roc::hostnumerics;
    Tensor paddedTensor(ScalarType::Int32, Layout(Shape{2, 2}, std::vector<ptrdiff_t>{1, 3}, 1));
    paddedTensor.storeFrom({0, 0}, 4, truncateAndWrap);
    paddedTensor.storeFrom({1, 1}, 9, truncateAndWrap);
    require(paddedTensor.loadAs<int32_t>({0, 0}, truncateAndWrap) == 4 &&
                paddedTensor.loadAs<int32_t>({1, 1}, truncateAndWrap) == 9,
            "Strided tensor layout mismatch.");
    requireError([&] { (void)paddedTensor.reshapeSharingStorage(Shape{4}); },
                 "Tensor reshape accepted a noncontiguous layout.");

    Tensor paddedAlias = paddedTensor;
    paddedAlias.storeFrom({0, 1}, 12, truncateAndWrap);
    require(paddedTensor.loadAs<int32_t>({0, 1}, truncateAndWrap) == 12,
            "Tensor aliases did not share storage.");
    const Tensor constPaddedAlias = paddedTensor;
    constPaddedAlias.storeFrom({1, 0}, 15, truncateAndWrap);
    require(paddedTensor.loadAs<int32_t>({1, 0}, truncateAndWrap) == 15,
            "Const tensor handle did not retain shallow mutability.");

    const std::array<int32_t, 3> reversedStorage{1, 2, 3};
    const Tensor reversed = Tensor::copyEncodedBackingStorage(
        ScalarType::Int32, Layout(Shape{3}, std::vector<ptrdiff_t>{-1}, 2),
        std::as_bytes(std::span<const int32_t>(reversedStorage)));
    require(reversed.loadAs<int32_t>({0}, truncateAndWrap) == 3 &&
                reversed.loadAs<int32_t>({2}, truncateAndWrap) == 1,
            "Negative-stride tensor layout mismatch.");
    const Tensor reversedFloat = reversed.copyConvertedTo(ScalarType::Float32, truncateAndWrap);
    require(reversedFloat.layout() == reversed.layout() &&
                reversedFloat.loadAs<float>({0}, truncateAndWrap) == 3.0f &&
                reversedFloat.loadAs<float>({2}, truncateAndWrap) == 1.0f,
            "Tensor conversion did not preserve the logical layout.");
}
}  // namespace
