// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <roc/hostnumerics/storage_size.hpp>
#include <roc/hostnumerics/tensor.hpp>

#include "detail/layout_analysis.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics {
namespace {
constexpr size_t conversionBlockElements = size_t{64} * 1024;
// Opposite contiguous orders use square tiles. A side spans at least one cache line in the wider
// encoding, while the minimum avoids excessive block counts for wide scalar representations.
constexpr size_t assumedCacheLineBytes = 64;
constexpr size_t minimumTileExtent = 16;
constexpr size_t float16LookupMinimumElements = 4 * conversionBlockElements;

const std::array<float, size_t{1} << 16>& float16DecodeTable() {
    static const std::array<float, size_t{1} << 16> values = [] {
        std::array<float, size_t{1} << 16> result{};
        for (size_t value = 0; value < result.size(); ++value)
            result[value] =
                detail::decodeSmallFloat<ScalarType::Float16>(static_cast<uint16_t>(value));
        return result;
    }();
    return values;
}

using detail::CopyConvertedRangeFunction;

template <typename SourceTag, typename DestinationTag, bool UseFloat16Lookup>
void copyConvertedRange(std::span<const std::byte> sourceStorage, detail::StridedOffsets source,
                        std::span<std::byte> destinationStorage, detail::StridedOffsets destination,
                        size_t count, const ScalarConversionOptions& options) {
    if constexpr (SourceTag::type == DestinationTag::type) {
        if constexpr (!std::is_void_v<typename SourceTag::Storage>) {
            if (source.stride == 1 && destination.stride == 1) {
                constexpr size_t bytes = sizeof(typename SourceTag::Storage);
                std::memcpy(
                    destinationStorage.data() + static_cast<size_t>(destination.base) * bytes,
                    sourceStorage.data() + static_cast<size_t>(source.base) * bytes, count * bytes);
                return;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const auto code = detail::preparedReadCode<SourceTag>(sourceStorage, source[i]);
            detail::preparedWriteCode<DestinationTag>(destinationStorage, destination[i], code);
        }
        return;
    }

    const auto convert = [&]<typename Intermediate>() {
        const float* float16Values = nullptr;
        if constexpr (UseFloat16Lookup) float16Values = float16DecodeTable().data();
        for (size_t i = 0; i < count; ++i) {
            const auto code = detail::preparedReadCode<SourceTag>(sourceStorage, source[i]);
            Intermediate value;
            if constexpr (UseFloat16Lookup)
                value = float16Values[code];
            else
                value = detail::decodeScalarCode<SourceTag, Intermediate>(code, options);
            detail::preparedWriteCode<DestinationTag>(
                destinationStorage, destination[i],
                detail::encodeTensorScalarCode<DestinationTag>(value, options));
        }
    };

    // All floating encodings except FP64 decode exactly to float, component by component.
    using Component =
        std::conditional_t<scalarComponentType(SourceTag::type) == ScalarType::Float64, double,
                           float>;
    constexpr ScalarCategory sourceCategory = scalarTypeInfo(SourceTag::type).category;
    if constexpr (sourceCategory == ScalarCategory::Boolean ||
                  sourceCategory == ScalarCategory::UnsignedInteger)
        convert.template operator()<uint64_t>();
    else if constexpr (sourceCategory == ScalarCategory::SignedInteger)
        convert.template operator()<int64_t>();
    else if constexpr (sourceCategory == ScalarCategory::Complex)
        convert.template operator()<std::complex<Component>>();
    else
        convert.template operator()<Component>();
}

CopyConvertedRangeFunction copyConvertedRangeFunction(ScalarType sourceType,
                                                      ScalarType destinationType,
                                                      bool useFloat16Lookup) {
    return visitScalarType(sourceType, [&]<typename SourceTag>() {
        return visitScalarType(
            destinationType, [&]<typename DestinationTag>() -> CopyConvertedRangeFunction {
                if constexpr (SourceTag::type == ScalarType::Float16) {
                    if (useFloat16Lookup)
                        return &copyConvertedRange<SourceTag, DestinationTag, true>;
                }
                return &copyConvertedRange<SourceTag, DestinationTag, false>;
            });
    });
}

Permutation preferredTraversalOrder(const Layout& source, const Layout& destination) {
    std::vector<size_t> axes = detail::ascendingIndexOrder(source.shape().rank());
    std::stable_sort(axes.begin(), axes.end(), [&](size_t left, size_t right) {
        const auto a = detail::strideMagnitude(source.strides()[left]);
        const auto b = detail::strideMagnitude(source.strides()[right]);
        if (a != b) return a > b;
        return detail::strideMagnitude(destination.strides()[left]) >
               detail::strideMagnitude(destination.strides()[right]);
    });
    return Permutation(std::move(axes));
}
}  // namespace

detail::TensorConversion::TensorConversion(const Tensor& source, Tensor destination,
                                           const ScalarConversionOptions& options)
    : m_source(source), m_destination(std::move(destination)), m_options(options) {
    if (m_source.shape() != m_destination.shape())
        throw std::runtime_error("Tensor conversion requires matching source and output shapes.");
    if (m_destination.layout() != m_source.layout() &&
        !detail::hasProvablyDistinctElementOffsets(m_destination.layout()))
        throw std::runtime_error(
            "Tensor conversion cannot prove that the destination offsets are distinct.");
    if (detail::byteRangesOverlap(m_source.rawEncodedBackingStorage(),
                                  m_destination.rawEncodedBackingStorage()))
        throw std::runtime_error("Tensor conversion source and destination storage overlap.");

    const size_t elements = m_source.elementCount();
    m_copyRange = copyConvertedRangeFunction(
        m_source.type(), m_destination.type(),
        m_source.type() == ScalarType::Float16 && elements >= float16LookupMinimumElements);
    if (elements == 0) return;

    const bool sourceFirst =
        detail::isContiguous(m_source.layout(), detail::reverseIndexOrder(m_source.shape().rank()));
    const bool sourceLast = detail::isContiguous(
        m_source.layout(), detail::ascendingIndexOrder(m_source.shape().rank()));
    const bool destinationFirst = detail::isContiguous(
        m_destination.layout(), detail::reverseIndexOrder(m_destination.shape().rank()));
    const bool destinationLast = detail::isContiguous(
        m_destination.layout(), detail::ascendingIndexOrder(m_destination.shape().rank()));
    // Matching dense orders are one physical range even when their logical index order differs.
    if ((sourceFirst && destinationFirst) || (sourceLast && destinationLast)) {
        m_traversal = Traversal::Linear;
        m_blockCount = elements / conversionBlockElements +
                       static_cast<size_t>(elements % conversionBlockElements != 0);
        return;
    }

    const bool byteAddressable = !scalarTypeInfo(m_source.type()).isPacked() &&
                                 !scalarTypeInfo(m_destination.type()).isPacked();
    // Opposite dense matrix orders need cache-local tiles. Every other layout uses complete
    // inner-dimension runs, so arbitrary affine layouts retain the same conversion contract.
    if (byteAddressable && m_source.shape().rank() == 2 &&
        ((sourceFirst && destinationLast) || (sourceLast && destinationFirst))) {
        m_traversal = Traversal::TiledMatrix;
        m_sourceFirstDimensionFastest = sourceFirst;
        const size_t sourceBytes = scalarTypeInfo(m_source.type()).storageBits / 8;
        const size_t destinationBytes = scalarTypeInfo(m_destination.type()).storageBits / 8;
        m_tileExtent = std::max(minimumTileExtent,
                                assumedCacheLineBytes / std::max(sourceBytes, destinationBytes));
        const size_t rowTiles = m_source.shape()[0] / m_tileExtent +
                                static_cast<size_t>(m_source.shape()[0] % m_tileExtent != 0);
        const size_t columnTiles = m_source.shape()[1] / m_tileExtent +
                                   static_cast<size_t>(m_source.shape()[1] % m_tileExtent != 0);
        m_blockCount = rowTiles * columnTiles;
        return;
    }

    m_traversal = Traversal::General;
    m_indexOrder = preferredTraversalOrder(m_source.layout(), m_destination.layout());
    m_blockCount = elements / conversionBlockElements +
                   static_cast<size_t>(elements % conversionBlockElements != 0);
}

size_t detail::TensorConversion::elementCount() const {
    return m_source.elementCount();
}

size_t detail::TensorConversion::blockCount() const {
    return m_blockCount;
}

bool detail::TensorConversion::canParallelize() const {
    return !scalarTypeInfo(m_destination.type()).isPacked() &&
           detail::hasProvablyDistinctElementOffsets(m_destination.layout());
}

void detail::TensorConversion::copyBlock(size_t block) const {
    if (block >= m_blockCount)
        throw std::runtime_error("Tensor conversion block index is out of range.");
    const auto sourceStorage = m_source.rawEncodedBackingStorage();
    const auto destinationStorage = m_destination.rawEncodedBackingStorage();

    if (m_traversal == Traversal::Linear) {
        const size_t first = block * conversionBlockElements;
        const size_t count = std::min(conversionBlockElements, elementCount() - first);
        const auto offset = static_cast<ptrdiff_t>(first);
        m_copyRange(sourceStorage, {m_source.layout().offset() + offset, 1}, destinationStorage,
                    {m_destination.layout().offset() + offset, 1}, count, m_options);
        return;
    }

    if (m_traversal == Traversal::TiledMatrix) {
        const size_t rows = m_source.shape()[0];
        const size_t columns = m_source.shape()[1];
        const size_t rowTiles = rows / m_tileExtent + static_cast<size_t>(rows % m_tileExtent != 0);
        const size_t rowBase = block % rowTiles * m_tileExtent;
        const size_t columnBase = block / rowTiles * m_tileExtent;
        const size_t blockRows = std::min(m_tileExtent, rows - rowBase);
        const size_t blockColumns = std::min(m_tileExtent, columns - columnBase);
        const size_t innerAxis = m_sourceFirstDimensionFastest ? 0 : 1;
        const size_t outerAxis = 1 - innerAxis;
        const std::array extents{blockRows, blockColumns};
        const std::array origin{rowBase, columnBase};
        const auto lineStarts = [&](const Layout& layout) {
            return StridedOffsets{preparedElementOffset(layout, origin),
                                  layout.strides()[outerAxis]};
        };
        const auto source = lineStarts(m_source.layout());
        const auto destination = lineStarts(m_destination.layout());
        const ptrdiff_t sourceStride = m_source.layout().strides()[innerAxis];
        const ptrdiff_t destinationStride = m_destination.layout().strides()[innerAxis];
        for (size_t i = 0; i < extents[outerAxis]; ++i) {
            m_copyRange(sourceStorage, {source[i], sourceStride}, destinationStorage,
                        {destination[i], destinationStride}, extents[innerAxis], m_options);
        }
        return;
    }

    const size_t first = block * conversionBlockElements;
    const size_t count = std::min(conversionBlockElements, elementCount() - first);
    const size_t pastLast = first + count;
    detail::forEachOffsetRun(std::array{&m_source.layout(), &m_destination.layout()}, *m_indexOrder,
                             IndexRange(first, pastLast, 1), [&](const detail::OffsetRun<2>& run) {
                                 m_copyRange(sourceStorage, run.offsets[0], destinationStorage,
                                             run.offsets[1], run.count, m_options);
                             });
}

void detail::TensorConversion::copyAll() const {
    for (size_t block = 0; block < blockCount(); ++block) copyBlock(block);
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

Tensor Tensor::select(size_t axis, size_t index) const {
    if (axis >= shape().rank() || index >= shape()[axis])
        throw std::runtime_error("Tensor selection axis or index is out of range.");

    ptrdiff_t offset = layout().offset();
    if (elementCount() != 0) {
        std::vector<size_t> origin(shape().rank(), 0);
        origin[axis] = index;
        offset = checkedElementOffset(origin);
    }
    std::vector<size_t> dimensions(shape().dimensions().begin(), shape().dimensions().end());
    std::vector<ptrdiff_t> strides(layout().strides().begin(), layout().strides().end());
    dimensions.erase(dimensions.begin() + static_cast<ptrdiff_t>(axis));
    strides.erase(strides.begin() + static_cast<ptrdiff_t>(axis));
    return shareStorageWithLayout(Layout(Shape(std::move(dimensions)), std::move(strides), offset));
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
    const auto unpadded =
        result.shareStorageWithLayout(Layout(this->shape(), result.layout().strides(), 0));
    unpadded.copyLogicalElementsFrom(*this);
    return result;
}

Tensor Tensor::permute(const Permutation& permutation) const {
    if (permutation.size() != shape().rank())
        throw std::runtime_error("Tensor permutation rank does not match the tensor.");

    return shareStorageWithLayout(Layout(Shape(permutation.apply(shape().dimensions())),
                                         permutation.apply(layout().strides()), layout().offset()));
}

Tensor Tensor::copyWithPermutedDimensions(const Permutation& permutation) const {
    const auto permuted = permute(permutation);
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
        throw std::runtime_error(
            std::string(detail::message(detail::StorageError::InvalidScalarType)));
    if (destinationLayout.shape() != shape())
        throw std::runtime_error("Tensor conversion requires matching source and output shapes.");
    if (destinationType == type() && destinationLayout == layout()) return deepCopy();
    if (destinationLayout != layout() &&
        !detail::hasProvablyDistinctElementOffsets(destinationLayout))
        throw std::runtime_error(
            "Tensor conversion cannot prove that the destination offsets are distinct.");

    const bool fullyWritesBackingStorage =
        !scalarTypeInfo(destinationType).isPacked() && destinationLayout.offset() == 0 &&
        (detail::isContiguous(destinationLayout,
                              detail::reverseIndexOrder(destinationLayout.shape().rank())) ||
         detail::isContiguous(destinationLayout,
                              detail::ascendingIndexOrder(destinationLayout.shape().rank())));
    Tensor result =
        fullyWritesBackingStorage
            ? Tensor::allocateUninitialized(destinationType, std::move(destinationLayout))
            : Tensor(destinationType, std::move(destinationLayout));
    detail::TensorConversion(*this, result, options).copyAll();
    return result;
}
}  // namespace roc::hostnumerics
