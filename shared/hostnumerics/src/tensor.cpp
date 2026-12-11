// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/shape.hpp>
#include <roc/hostnumerics/storage_size.hpp>
#include <roc/hostnumerics/tensor.hpp>

#include "detail/index_iteration.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics {
// Indices is an IndexRange or a std::set of flat indices.
template <typename Indices>
void Tensor::copySelectedElementsToEncodedStorageImpl(std::span<std::byte> destination,
                                                      const Indices& indices,
                                                      const Permutation& order) const {
    const size_t required = storageBytesForLayout(type(), layout());
    if (destination.size() < required)
        throw std::runtime_error("Tensor copy destination storage is too small.");
    const size_t selectedCount = [&] {
        if constexpr (std::is_same_v<Indices, IndexRange>)
            return indices.count();
        else
            return indices.size();
    }();
    const auto source = rawEncodedBackingStorage().first(required);
    destination = destination.first(required);
    if (selectedCount == 0 || source.data() == destination.data()) {
        detail::validateCoordinateSelection(indices, order, shape().rank(), elementCount());
        return;
    }

    const uint16_t bits = scalarTypeInfo(type()).storageBits;
    const auto forEachBitOffset = [&](auto&& copyElement) {
        shape().forEachCoordinate(indices, order, [&](std::span<const size_t> coordinates) {
            copyElement(detail::preparedBitOffset(
                type(), detail::preparedElementOffset(layout(), coordinates)));
        });
    };
    if (!detail::byteRangesOverlap(source, destination)) {
        forEachBitOffset([&](uint64_t offset) {
            detail::preparedCopyBitRange(source, offset, destination, offset, bits);
        });
        return;
    }

    detail::validateCoordinateSelection(indices, order, shape().rank(), elementCount());
    // Repeated offsets can make the selected encodings larger than the addressed span.
    // Keep their original offsets in scratch when that uses less storage.
    size_t scratchBytes = required;
    if (selectedCount <= std::numeric_limits<uint64_t>::max() / bits) {
        const uint64_t selectedBits = static_cast<uint64_t>(selectedCount) * bits;
        const uint64_t selectedBytes = selectedBits / 8 + (selectedBits % 8 != 0);
        if (selectedBytes < scratchBytes) scratchBytes = static_cast<size_t>(selectedBytes);
    }
    const bool compact = scratchBytes < required;
    std::vector<std::byte> staged(scratchBytes);
    uint64_t stagedOffset = 0;
    forEachBitOffset([&](uint64_t offset) {
        detail::preparedCopyBitRange(source, offset, staged, compact ? stagedOffset : offset, bits);
        if (compact) stagedOffset += bits;
    });
    stagedOffset = 0;
    forEachBitOffset([&](uint64_t offset) {
        detail::preparedCopyBitRange(staged, compact ? stagedOffset : offset, destination, offset,
                                     bits);
        if (compact) stagedOffset += bits;
    });
}

bool detail::byteRangesOverlap(std::span<const std::byte> left, std::span<const std::byte> right) {
    if (left.empty() || right.empty()) return false;
    const auto less = std::less<const std::byte*>{};
    return less(left.data(), right.data() + right.size()) &&
           less(right.data(), left.data() + left.size());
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
    copySelectedElementsToEncodedStorageImpl(destination, indices, order);
}

void Tensor::copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                                  const std::set<size_t>& indices,
                                                  const Permutation& order) const {
    copySelectedElementsToEncodedStorageImpl(destination, indices, order);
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
        throw std::runtime_error(
            "Tensor copy cannot prove that the destination offsets are distinct.");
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

}  // namespace roc::hostnumerics
