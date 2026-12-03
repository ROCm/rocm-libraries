// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <roc/hostnumerics/tensor.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "detail/index_iteration.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics {
namespace {
// Indices is an IndexRange or a std::set of flat indices.
template <typename Indices>
void copySelectedElementsToEncodedStorage(const Tensor& source, std::span<std::byte> destination,
                                          const Indices& indices, const Permutation& order) {
    const size_t required = storageBytesForLayout(source.type(), source.layout());
    if (destination.size() < required)
        throw std::runtime_error("Tensor copy destination storage is too small.");
    if (detail::byteRangesOverlap(source.rawEncodedBackingStorage(), destination)) {
        const Tensor staged(source.type(), source.layout());
        copySelectedElementsToEncodedStorage(source, staged.rawEncodedBackingStorage(), indices,
                                             order);
        copySelectedElementsToEncodedStorage(staged, destination, indices, order);
        return;
    }

    const uint16_t bits = scalarTypeInfo(source.type()).storageBits;
    source.shape().forEachCoordinate(indices, order, [&](std::span<const size_t> coordinates) {
        const uint64_t offset = detail::preparedBitOffset(
            source.type(), detail::preparedElementOffset(source.layout(), coordinates));
        detail::preparedCopyBitRange(source.rawEncodedBackingStorage(), offset, destination, offset,
                                     bits);
    });
}
}  // namespace

std::string detail::message(const StorageFailure& failure) {
    if (const auto* layoutFailure = std::get_if<LayoutFailure>(&failure))
        return layoutFailure->message();
    switch (std::get<StorageError>(failure)) {
        case StorageError::InvalidScalarType:
            return "Invalid Tensor scalar type.";
        case StorageError::BeforeStorageBase:
            return "Tensor layout addresses before the storage base.";
        case StorageError::SizeOverflow:
            return "Tensor storage size overflow.";
        case StorageError::ByteCountOverflow:
            return "Tensor storage byte count overflow.";
    }
    return "Unknown Tensor storage error.";
}

detail::Expected<size_t, detail::StorageFailure> detail::getStorageBytesForLayout(
    ScalarType type, const Layout& layout) noexcept {
    if (!isConcreteScalarType(type)) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::InvalidScalarType));
    }
    const auto bounds = layout.getElementBounds();
    if (!bounds) return detail::Unexpected(detail::StorageFailure(bounds.error()));
    if (!*bounds) return 0;
    const auto [lower, upper] = **bounds;
    if (lower < 0) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::BeforeStorageBase));
    }
    const uint64_t bits = scalarTypeInfo(type).storageBits;
    const uint64_t elementCount = static_cast<uint64_t>(upper) + 1;
    if (elementCount > std::numeric_limits<uint64_t>::max() / bits) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::SizeOverflow));
    }
    const uint64_t totalBits = elementCount * bits;
    const uint64_t bytes = totalBits / 8 + static_cast<uint64_t>(totalBits % 8 != 0);
    if (bytes > std::numeric_limits<size_t>::max()) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::ByteCountOverflow));
    }
    return static_cast<size_t>(bytes);
}

size_t storageBytesForLayout(ScalarType type, const Layout& layout) {
    const auto result = detail::getStorageBytesForLayout(type, layout);
    if (!result) throw std::runtime_error(detail::message(result.error()));
    return *result;
}

Tensor::Tensor(ScalarType type, Shape shape)
    : Tensor(type, Layout::contiguousLastDimensionFastest(shape)) {}

Tensor::Tensor(ScalarType type, Layout layout)
    : Tensor(type, std::move(layout), Initialization::Zero) {}

Tensor::Tensor(ScalarType type, Layout layout, Initialization initialization) {
    const size_t bytes = storageBytesForLayout(type, layout);
    if (initialization == Initialization::Uninitialized && scalarTypeInfo(type).isPacked())
        throw std::runtime_error(
            "Uninitialized Tensor allocation requires a byte-addressable scalar type.");
    auto owner = initialization == Initialization::Zero
                     ? std::make_shared<std::byte[]>(bytes)
                     : std::make_shared_for_overwrite<std::byte[]>(bytes);
    m_view = std::make_shared<View>(type, std::move(layout), owner,
                                    std::span<std::byte>(owner.get(), bytes));
}

Tensor::Tensor(ScalarType type, Layout layout, std::shared_ptr<void> lifetimeAnchor,
               std::span<std::byte> bytes) {
    if (!bytes.empty() && lifetimeAnchor.use_count() == 0)
        throw std::runtime_error("Nonempty Tensor storage requires a lifetime anchor.");
    if (bytes.size() < storageBytesForLayout(type, layout))
        throw std::runtime_error("Tensor storage is too small for its layout.");
    m_view = std::make_shared<View>(type, std::move(layout), std::move(lifetimeAnchor), bytes);
}

Tensor Tensor::allocateUninitialized(ScalarType type, Layout layout) {
    return Tensor(type, std::move(layout), Initialization::Uninitialized);
}

Tensor Tensor::allocateUninitialized(ScalarType type, Shape shape) {
    return allocateUninitialized(type, Layout::contiguousLastDimensionFastest(shape));
}

Tensor Tensor::copyEncodedBackingStorage(ScalarType type, Layout layout,
                                         std::span<const std::byte> storage) {
    auto owner = std::make_shared_for_overwrite<std::byte[]>(storage.size());
    const Tensor result(type, std::move(layout), owner, std::span(owner.get(), storage.size()));
    std::ranges::copy(storage, result.rawEncodedBackingStorage().begin());
    return result;
}

Tensor Tensor::takeOwnershipOfEncodedBackingStorage(ScalarType type, Layout layout,
                                                    std::vector<std::byte> storage) {
    auto owner = std::make_shared<std::vector<std::byte>>(std::move(storage));
    return Tensor(type, std::move(layout), owner, std::span<std::byte>(*owner));
}

Tensor Tensor::shareExternalMutableBackingStorage(ScalarType type, Layout layout,
                                                  std::shared_ptr<void> lifetimeAnchor,
                                                  std::span<std::byte> storage) {
    return Tensor(type, std::move(layout), std::move(lifetimeAnchor), storage);
}

Tensor Tensor::shareStorageWithLayout(Layout layout) const {
    return Tensor(type(), std::move(layout), m_view->lifetimeAnchor, rawEncodedBackingStorage());
}

Tensor Tensor::deepCopy() const {
    return copyEncodedBackingStorage(type(), layout(), rawEncodedBackingStorage());
}

void Tensor::copyLogicalElementsToEncodedStorage(std::span<std::byte> destination) const {
    copySelectedElementsToEncodedStorage(destination, IndexRange::all(elementCount()),
                                         Permutation::identity(shape().rank()));
}

void Tensor::copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                                  const IndexRange& indices,
                                                  const Permutation& order) const {
    ::roc::hostnumerics::copySelectedElementsToEncodedStorage(*this, destination, indices, order);
}

void Tensor::copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                                  const std::set<size_t>& indices,
                                                  const Permutation& order) const {
    ::roc::hostnumerics::copySelectedElementsToEncodedStorage(*this, destination, indices, order);
}

Tensor Tensor::copySelectedElements(std::span<const size_t> linearIndices,
                                    const Permutation& indexOrder) const {
    Tensor result(type(), Shape{linearIndices.size()});
    const uint16_t bits = scalarTypeInfo(type()).storageBits;
    // The result layout has already validated that all offsets fit ptrdiff_t.
    size_t destinationIndex = 0;
    shape().forEachCoordinate(linearIndices, indexOrder, [&](std::span<const size_t> indices) {
        detail::preparedCopyBitRange(
            rawEncodedBackingStorage(),
            detail::preparedBitOffset(type(), detail::preparedElementOffset(layout(), indices)),
            result.rawEncodedBackingStorage(),
            detail::preparedBitOffset(type(), static_cast<ptrdiff_t>(destinationIndex)), bits);
        ++destinationIndex;
    });
    return result;
}

void Tensor::copyLogicalElementsFrom(const Tensor& source) const {
    if (type() != source.type())
        throw std::runtime_error("Tensor copy requires matching scalar types.");
    if (shape() != source.shape())
        throw std::runtime_error("Tensor copy requires matching shapes.");
    const bool sameLayout = layout() == source.layout();
    if (sameLayout && rawEncodedBackingStorage().data() == source.rawEncodedBackingStorage().data())
        return;
    if (!sameLayout && !detail::hasProvablyDistinctElementOffsets(layout()))
        throw std::runtime_error("Tensor copy requires non-overlapping destination elements.");
    if (detail::byteRangesOverlap(rawEncodedBackingStorage(), source.rawEncodedBackingStorage())) {
        Tensor staged(source.type(), source.layout());
        staged.copyLogicalElementsFrom(source);
        copyLogicalElementsFrom(staged);
        return;
    }
    // The same-type traversal copies encodings and never converts a value.
    detail::TensorConversion(source, *this,
                             {IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap})
        .copyAll();
}

Tensor Tensor::reshapeSharingStorage(Shape shape) const {
    if (shape.elementCount() != elementCount())
        throw std::runtime_error("Tensor reshape requires the same logical element count.");
    if (elementCount() != 0 && !detail::isContiguousLastDimensionFastest(layout()))
        throw std::runtime_error(
            "Tensor reshape requires a contiguous last-dimension-fastest layout.");
    const Layout contiguous = Layout::contiguousLastDimensionFastest(shape);
    return shareStorageWithLayout(
        Layout(std::move(shape), contiguous.strides(), layout().offset()));
}

Tensor Tensor::expandDims(size_t axis) const {
    if (axis > shape().rank())
        throw std::runtime_error("Tensor expansion axis exceeds the destination rank.");
    std::vector<size_t> dimensions(shape().dimensions().begin(), shape().dimensions().end());
    std::vector<ptrdiff_t> strides(layout().strides().begin(), layout().strides().end());
    dimensions.insert(dimensions.begin() + static_cast<ptrdiff_t>(axis), 1);
    strides.insert(strides.begin() + static_cast<ptrdiff_t>(axis), 0);
    return shareStorageWithLayout(
        Layout(Shape(std::move(dimensions)), std::move(strides), layout().offset()));
}

Tensor Tensor::broadcastTo(Shape shape) const {
    if (shape.rank() < this->shape().rank())
        throw std::runtime_error("Tensor cannot broadcast to a lower-rank shape.");

    if (!detail::canBroadcastTo(this->shape().dimensions(), shape.dimensions()))
        throw std::runtime_error("Tensor cannot broadcast to the requested shape.");
    std::vector<ptrdiff_t> strides(shape.rank(), 0);
    const size_t leadingDimensions = shape.rank() - this->shape().rank();
    for (size_t sourceDimension = 0; sourceDimension < this->shape().rank(); ++sourceDimension) {
        const size_t destinationDimension = leadingDimensions + sourceDimension;
        const size_t sourceExtent = this->shape()[sourceDimension];
        const size_t destinationExtent = shape[destinationDimension];
        if (sourceExtent == destinationExtent)
            strides[destinationDimension] = layout().stride(sourceDimension);
    }
    return shareStorageWithLayout(Layout(std::move(shape), std::move(strides), layout().offset()));
}

Tensor Tensor::copyWithZeroPadding(Shape shape) const {
    if (shape.rank() != this->shape().rank())
        throw std::runtime_error("Tensor padding requires the same rank.");
    for (size_t dimension = 0; dimension < shape.rank(); ++dimension) {
        if (shape[dimension] < this->shape()[dimension])
            throw std::runtime_error("Tensor padding cannot shrink a dimension.");
    }

    Tensor result(type(), std::move(shape));
    result.shareStorageWithLayout(Layout(this->shape(), result.layout().strides(), 0))
        .copyLogicalElementsFrom(*this);
    return result;
}

Tensor Tensor::copyWithPermutedDimensions(const Permutation& permutation) const {
    if (permutation.size() != shape().rank())
        throw std::runtime_error("Tensor permutation rank does not match the tensor.");

    const Tensor permuted =
        shareStorageWithLayout(Layout(Shape(permutation.apply(shape().dimensions())),
                                      permutation.apply(layout().strides()), layout().offset()));
    Tensor result(type(), permuted.shape());
    result.copyLogicalElementsFrom(permuted);
    return result;
}

Tensor Tensor::copyConvertedTo(ScalarType destinationType,
                               const ScalarConversionOptions& options) const {
    return copyConvertedTo(destinationType, layout(), options);
}

Tensor Tensor::copyConvertedTo(ScalarType destinationType, Layout destinationLayout,
                               const ScalarConversionOptions& options) const {
    if (!isConcreteScalarType(destinationType))
        throw std::runtime_error(detail::message(detail::StorageError::InvalidScalarType));
    if (destinationLayout.shape() != shape())
        throw std::runtime_error("Tensor conversion requires matching source and output shapes.");
    if (destinationType == type() && destinationLayout == layout()) return deepCopy();
    if (destinationLayout != layout() &&
        !detail::hasProvablyDistinctElementOffsets(destinationLayout))
        throw std::runtime_error(
            "Tensor conversion requires non-overlapping destination elements when relayouting.");

    const bool fullyWritesBackingStorage =
        !scalarTypeInfo(destinationType).isPacked() && destinationLayout.offset() == 0 &&
        (detail::isContiguousFirstDimensionFastest(destinationLayout) ||
         detail::isContiguousLastDimensionFastest(destinationLayout));
    Tensor result =
        fullyWritesBackingStorage
            ? Tensor::allocateUninitialized(destinationType, std::move(destinationLayout))
            : Tensor(destinationType, std::move(destinationLayout));
    detail::TensorConversion(*this, result, options).copyAll();
    return result;
}
}  // namespace roc::hostnumerics
