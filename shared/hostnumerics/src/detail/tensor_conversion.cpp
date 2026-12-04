// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "tensor_conversion.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <roc/hostnumerics/tensor.hpp>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "layout_analysis.hpp"
#include "layout_iteration.hpp"
#include "prepared_scalar_storage.hpp"
#include "tensor_storage.hpp"

namespace roc::hostnumerics::detail {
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
            result[value] = decodeSmallFloat<ScalarType::Float16>(static_cast<uint16_t>(value));
        return result;
    }();
    return values;
}

using CopyConvertedRangeFunction = void (*)(std::span<const std::byte>, ptrdiff_t, ptrdiff_t,
                                            std::span<std::byte>, ptrdiff_t, ptrdiff_t, size_t,
                                            const ScalarConversionOptions&);

void requireFloat32Range(double value) {
    if (std::isfinite(value) && std::abs(value) > std::numeric_limits<float>::max())
        throw std::runtime_error("Finite value exceeds the Float32 range.");
}

template <typename Tag, NativeScalar Source>
ScalarCode<Tag> encodeConvertedScalarCode(Source value, const ScalarConversionOptions& options) {
    constexpr ScalarCategory category = scalarTypeInfo(Tag::type).category;
    if constexpr (isComplexScalar<Source> && category != ScalarCategory::Complex) {
        if (value.imag() != 0)
            throw std::runtime_error(
                "Conversion to a non-complex type requires a zero imaginary part.");
        return encodeConvertedScalarCode<Tag>(value.real(), options);
    } else if constexpr (category == ScalarCategory::SignedInteger ||
                         category == ScalarCategory::UnsignedInteger) {
        return static_cast<ScalarCode<Tag>>(convertToIntegerBits<true>(
            value, Tag::storageBits, category == ScalarCategory::SignedInteger,
            options.integerRounding, options.integerOverflow));
    } else {
        if constexpr (Tag::type == ScalarType::Float32 && std::is_same_v<Source, double>)
            requireFloat32Range(value);
        if constexpr (Tag::type == ScalarType::ComplexFloat32 &&
                      std::is_same_v<Source, std::complex<double>>) {
            requireFloat32Range(value.real());
            requireFloat32Range(value.imag());
        }
        if constexpr (Tag::type == ScalarType::E4M3 || Tag::type == ScalarType::E5M3 ||
                      Tag::type == ScalarType::E8M0)
            requireEncodableValue(Tag::type, value);
        return encodeScalarCode<Tag>(value, options);
    }
}

template <typename SourceTag, typename DestinationTag, bool UseFloat16Lookup>
void copyConvertedRange(std::span<const std::byte> sourceStorage, ptrdiff_t sourceOffset,
                        ptrdiff_t sourceStride, std::span<std::byte> destinationStorage,
                        ptrdiff_t destinationOffset, ptrdiff_t destinationStride, size_t count,
                        const ScalarConversionOptions& options) {
    if constexpr (SourceTag::type == DestinationTag::type) {
        if constexpr (!std::is_void_v<typename SourceTag::Storage>) {
            using Storage = typename SourceTag::Storage;
            if (sourceStride == 1 && destinationStride == 1) {
                std::memcpy(
                    destinationStorage.data() +
                        static_cast<size_t>(destinationOffset) * sizeof(Storage),
                    sourceStorage.data() + static_cast<size_t>(sourceOffset) * sizeof(Storage),
                    count * sizeof(Storage));
                return;
            }
            for (size_t index = 0; index < count; ++index) {
                Storage encoded;
                std::memcpy(
                    &encoded,
                    sourceStorage.data() + static_cast<size_t>(sourceOffset) * sizeof(Storage),
                    sizeof(encoded));
                std::memcpy(destinationStorage.data() +
                                static_cast<size_t>(destinationOffset) * sizeof(Storage),
                            &encoded, sizeof(encoded));
                if (index + 1 < count) {
                    sourceOffset += sourceStride;
                    destinationOffset += destinationStride;
                }
            }
        } else {
            constexpr uint16_t bits = scalarTypeInfo(SourceTag::type).storageBits;
            for (size_t index = 0; index < count; ++index) {
                preparedCopyBitRange(
                    sourceStorage, preparedBitOffset(SourceTag::type, sourceOffset),
                    destinationStorage, preparedBitOffset(DestinationTag::type, destinationOffset),
                    bits);
                if (index + 1 < count) {
                    sourceOffset += sourceStride;
                    destinationOffset += destinationStride;
                }
            }
        }
        return;
    }

    const auto convert = [&]<typename Intermediate>() {
        const float* float16Values = nullptr;
        if constexpr (UseFloat16Lookup && SourceTag::type == ScalarType::Float16)
            float16Values = float16DecodeTable().data();
        for (size_t index = 0; index < count; ++index) {
            Intermediate value;
            if constexpr (!std::is_void_v<typename SourceTag::Storage>) {
                typename SourceTag::Storage encoded;
                std::memcpy(&encoded,
                            sourceStorage.data() + static_cast<size_t>(sourceOffset) *
                                                       sizeof(typename SourceTag::Storage),
                            sizeof(encoded));
                if constexpr (UseFloat16Lookup && SourceTag::type == ScalarType::Float16)
                    value = convertNativeScalar<Intermediate>(float16Values[encoded], options);
                else
                    value = decodeScalarCode<SourceTag, Intermediate>(encoded, options);
            } else {
                value = preparedDecodeScalarKnown<SourceTag, Intermediate>(sourceStorage,
                                                                           sourceOffset, options);
            }

            const auto encoded = encodeConvertedScalarCode<DestinationTag>(value, options);
            if constexpr (!std::is_void_v<typename DestinationTag::Storage>) {
                std::memcpy(destinationStorage.data() +
                                static_cast<size_t>(destinationOffset) * sizeof(encoded),
                            &encoded, sizeof(encoded));
            } else {
                writePackedCode(destinationStorage,
                                preparedBitOffset(DestinationTag::type, destinationOffset),
                                DestinationTag::storageBits, encoded);
            }
            if (index + 1 < count) {
                sourceOffset += sourceStride;
                destinationOffset += destinationStride;
            }
        }
    };

    constexpr ScalarCategory sourceCategory = scalarTypeInfo(SourceTag::type).category;
    if constexpr (sourceCategory == ScalarCategory::Boolean ||
                  sourceCategory == ScalarCategory::UnsignedInteger)
        convert.template operator()<uint64_t>();
    else if constexpr (sourceCategory == ScalarCategory::SignedInteger)
        convert.template operator()<int64_t>();
    else if constexpr (sourceCategory == ScalarCategory::Complex)
        convert.template operator()<std::complex<double>>();
    else
        convert.template operator()<double>();
}

CopyConvertedRangeFunction copyConvertedRangeFunction(ScalarType sourceType,
                                                      ScalarType destinationType,
                                                      bool useFloat16Lookup) {
    return visitScalarType(
        sourceType,
        [destinationType, useFloat16Lookup]<typename SourceTag>() -> CopyConvertedRangeFunction {
            if constexpr (SourceTag::type == ScalarType::Float16) {
                return visitScalarType(
                    destinationType,
                    [useFloat16Lookup]<typename DestinationTag>() -> CopyConvertedRangeFunction {
                        return useFloat16Lookup
                                   ? &copyConvertedRange<SourceTag, DestinationTag, true>
                                   : &copyConvertedRange<SourceTag, DestinationTag, false>;
                    });
            } else {
                return visitScalarType(
                    destinationType, []<typename DestinationTag>() -> CopyConvertedRangeFunction {
                        return &copyConvertedRange<SourceTag, DestinationTag, false>;
                    });
            }
        });
}

std::vector<size_t> preferredTraversalOrder(const Layout& source, const Layout& destination) {
    std::vector<size_t> axes(source.shape().rank());
    std::iota(axes.begin(), axes.end(), size_t{0});
    std::stable_sort(axes.begin(), axes.end(), [&](size_t left, size_t right) {
        const auto a = strideMagnitude(source.strides()[left]);
        const auto b = strideMagnitude(source.strides()[right]);
        if (a != b) return a > b;
        return strideMagnitude(destination.strides()[left]) >
               strideMagnitude(destination.strides()[right]);
    });
    return axes;
}
}  // namespace

TensorConversion::TensorConversion(const Tensor& source, Tensor destination,
                                   const ScalarConversionOptions& options)
    : m_source(source), m_destination(std::move(destination)), m_options(options) {
    if (m_source.shape() != m_destination.shape())
        throw std::runtime_error("Tensor conversion requires matching source and output shapes.");
    if (m_destination.layout() != m_source.layout() &&
        !hasProvablyDistinctElementOffsets(m_destination.layout()))
        throw std::runtime_error(
            "Tensor conversion cannot prove that the destination offsets are distinct.");
    if (byteRangesOverlap(m_source.rawEncodedBackingStorage(),
                          m_destination.rawEncodedBackingStorage()))
        throw std::runtime_error("Tensor conversion source and destination storage overlap.");

    const size_t elements = m_source.elementCount();
    m_copyRange = copyConvertedRangeFunction(
        m_source.type(), m_destination.type(),
        m_source.type() == ScalarType::Float16 && elements >= float16LookupMinimumElements);
    if (elements == 0) return;

    const bool sourceFirst = isContiguousFirstDimensionFastest(m_source.layout());
    const bool sourceLast = isContiguousLastDimensionFastest(m_source.layout());
    const bool destinationFirst = isContiguousFirstDimensionFastest(m_destination.layout());
    const bool destinationLast = isContiguousLastDimensionFastest(m_destination.layout());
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

size_t TensorConversion::elementCount() const {
    return m_source.elementCount();
}

size_t TensorConversion::blockCount() const {
    return m_blockCount;
}

void TensorConversion::copyBlock(size_t block) const {
    if (block >= m_blockCount)
        throw std::runtime_error("Tensor conversion block index is out of range.");
    const auto sourceStorage = m_source.rawEncodedBackingStorage();
    const auto destinationStorage = m_destination.rawEncodedBackingStorage();

    if (m_traversal == Traversal::Linear) {
        const size_t first = block * conversionBlockElements;
        const size_t count = std::min(conversionBlockElements, elementCount() - first);
        m_copyRange(sourceStorage, m_source.layout().offset() + static_cast<ptrdiff_t>(first), 1,
                    destinationStorage,
                    m_destination.layout().offset() + static_cast<ptrdiff_t>(first), 1, count,
                    m_options);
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
        if (m_sourceFirstDimensionFastest) {
            for (size_t column = 0; column < blockColumns; ++column) {
                const size_t coordinateColumn = columnBase + column;
                m_copyRange(
                    sourceStorage,
                    m_source.layout().offset() +
                        static_cast<ptrdiff_t>(rowBase) * m_source.layout().stride(0) +
                        static_cast<ptrdiff_t>(coordinateColumn) * m_source.layout().stride(1),
                    m_source.layout().stride(0), destinationStorage,
                    m_destination.layout().offset() +
                        static_cast<ptrdiff_t>(rowBase) * m_destination.layout().stride(0) +
                        static_cast<ptrdiff_t>(coordinateColumn) * m_destination.layout().stride(1),
                    m_destination.layout().stride(0), blockRows, m_options);
            }
        } else {
            for (size_t row = 0; row < blockRows; ++row) {
                const size_t coordinateRow = rowBase + row;
                m_copyRange(
                    sourceStorage,
                    m_source.layout().offset() +
                        static_cast<ptrdiff_t>(coordinateRow) * m_source.layout().stride(0) +
                        static_cast<ptrdiff_t>(columnBase) * m_source.layout().stride(1),
                    m_source.layout().stride(1), destinationStorage,
                    m_destination.layout().offset() +
                        static_cast<ptrdiff_t>(coordinateRow) * m_destination.layout().stride(0) +
                        static_cast<ptrdiff_t>(columnBase) * m_destination.layout().stride(1),
                    m_destination.layout().stride(1), blockColumns, m_options);
            }
        }
        return;
    }

    const size_t first = block * conversionBlockElements;
    const size_t count = std::min(conversionBlockElements, elementCount() - first);
    const size_t pastLast = first + count;
    forEachLayoutOffsetPairRunRange(
        m_source.layout(), m_destination.layout(), m_indexOrder, first, pastLast,
        [&](size_t, ptrdiff_t sourceOffset, ptrdiff_t sourceStride, ptrdiff_t destinationOffset,
            ptrdiff_t destinationStride, size_t count) {
            m_copyRange(sourceStorage, sourceOffset, sourceStride, destinationStorage,
                        destinationOffset, destinationStride, count, m_options);
        });
}

void TensorConversion::copyAll() const {
    for (size_t block = 0; block < blockCount(); ++block) copyBlock(block);
}
}  // namespace roc::hostnumerics::detail
