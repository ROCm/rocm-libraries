// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/periodic_initialization.hpp>

#include "detail/layout_analysis.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "parallel_chunks.hpp"

namespace roc::hostnumerics {
namespace {
struct AxisPlan {
    size_t extent = 1;
    size_t period = 1;
    size_t dstStep = 0;
    size_t seedStride = 0;
    size_t seedStart = 0;
    bool reverse = false;
};

size_t addModulo(size_t a, size_t b, size_t period) noexcept {
    assert(a < period && b < period);
    return a >= period - b ? a - (period - b) : a + b;
}

size_t subModulo(size_t a, size_t b, size_t period) noexcept {
    assert(a < period && b < period);
    return a >= b ? a - b : period - (b - a);
}

void advanceSeedPosition(size_t& position, const AxisPlan& axis) noexcept {
    if (axis.reverse) {
        position = position == 0 ? axis.period - 1 : position - 1;
    } else {
        ++position;
        if (position == axis.period) position = 0;
    }
}

constexpr size_t maxRepeatChunkBytes = size_t{16} * 1024;

void copyUnitStrideBytes(std::span<const std::byte> source, size_t seedBase, const AxisPlan& inner,
                         size_t seedPos, std::span<std::byte> target, size_t dstOffset,
                         size_t count, size_t elemBytes) noexcept {
    std::byte* const dstPtr = target.data() + dstOffset * elemBytes;
    const size_t totalBytes = count * elemBytes;
    const size_t initialElements = std::min(count, inner.period);
    const size_t initialBytes = initialElements * elemBytes;
    if (!inner.reverse && inner.seedStride == 1) {
        const std::byte* const seedRow = source.data() + seedBase * elemBytes;
        const size_t firstRun = std::min(initialElements, inner.period - seedPos);
        std::memcpy(dstPtr, seedRow + seedPos * elemBytes, firstRun * elemBytes);
        if (firstRun < initialElements) {
            std::memcpy(dstPtr + firstRun * elemBytes, seedRow,
                        (initialElements - firstRun) * elemBytes);
        }
    } else {
        size_t pos = seedPos;
        for (size_t i = 0; i < initialElements; ++i) {
            std::memcpy(dstPtr + i * elemBytes,
                        source.data() + (seedBase + pos * inner.seedStride) * elemBytes, elemBytes);
            advanceSeedPosition(pos, inner);
        }
    }
    for (size_t written = initialBytes; written < totalBytes;) {
        const size_t chunk = std::min({written, totalBytes - written, maxRepeatChunkBytes});
        std::memcpy(dstPtr + written, dstPtr, chunk);
        written += chunk;
    }
}

void copyUnitStridePacked(std::span<const std::byte> source, size_t seedBase, const AxisPlan& inner,
                          size_t seedPos, std::span<std::byte> target, size_t dstOffset,
                          size_t count, uint16_t bits) noexcept {
    size_t currentDst = dstOffset;
    size_t remaining = count;
    size_t pos = seedPos;
    while (remaining > 0 && (static_cast<uint64_t>(currentDst) * bits) % 8 != 0) {
        detail::preparedCopyBitRange(
            source, static_cast<uint64_t>(seedBase + pos * inner.seedStride) * bits, target,
            static_cast<uint64_t>(currentDst) * bits, bits);
        ++currentDst;
        --remaining;
        advanceSeedPosition(pos, inner);
    }

    // Once aligned to a byte, packUnitElements elements occupy a whole number
    // of bytes, and cycleMultiplier periods repeat on a byte boundary.
    const size_t packUnitElements = 8 / std::gcd(static_cast<size_t>(bits), size_t{8});
    const size_t bulkElements = (remaining / packUnitElements) * packUnitElements;
    if (bulkElements > 0) {
        const size_t posAtBulkStart = pos;
        const size_t cycleMultiplier = packUnitElements / std::gcd(inner.period, packUnitElements);
        const size_t initialElements = inner.period <= bulkElements / cycleMultiplier
                                           ? inner.period * cycleMultiplier
                                           : bulkElements;
        for (size_t i = 0; i < initialElements; ++i) {
            detail::preparedCopyBitRange(
                source, static_cast<uint64_t>(seedBase + pos * inner.seedStride) * bits, target,
                static_cast<uint64_t>(currentDst + i) * bits, bits);
            advanceSeedPosition(pos, inner);
        }
        std::byte* const dstPtr =
            target.data() + static_cast<size_t>((static_cast<uint64_t>(currentDst) * bits) / 8);
        const size_t initialBytes =
            static_cast<size_t>((static_cast<uint64_t>(initialElements) * bits) / 8);
        const size_t bulkBytes =
            static_cast<size_t>((static_cast<uint64_t>(bulkElements) * bits) / 8);
        for (size_t written = initialBytes; written < bulkBytes;) {
            const size_t chunk = std::min({written, bulkBytes - written, maxRepeatChunkBytes});
            std::memcpy(dstPtr + written, dstPtr, chunk);
            written += chunk;
        }
        currentDst += bulkElements;
        remaining -= bulkElements;
        const size_t stepModulo = bulkElements % inner.period;
        pos = inner.reverse ? subModulo(posAtBulkStart, stepModulo, inner.period)
                            : addModulo(posAtBulkStart, stepModulo, inner.period);
    }

    while (remaining > 0) {
        detail::preparedCopyBitRange(
            source, static_cast<uint64_t>(seedBase + pos * inner.seedStride) * bits, target,
            static_cast<uint64_t>(currentDst) * bits, bits);
        ++currentDst;
        --remaining;
        advanceSeedPosition(pos, inner);
    }
}

void copyStridedRun(std::span<const std::byte> source, size_t seedBase, const AxisPlan& inner,
                    size_t seedPos, std::span<std::byte> target, size_t dstOffset, size_t count,
                    uint16_t bits) noexcept {
    size_t currentDst = dstOffset;
    size_t pos = seedPos;
    if (bits % 8 == 0) {
        const size_t elemBytes = bits / 8;
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(target.data() + currentDst * elemBytes,
                        source.data() + (seedBase + pos * inner.seedStride) * elemBytes, elemBytes);
            if (i + 1 < count) {
                currentDst += inner.dstStep;
                advanceSeedPosition(pos, inner);
            }
        }
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        detail::preparedCopyBitRange(
            source, static_cast<uint64_t>(seedBase + pos * inner.seedStride) * bits, target,
            static_cast<uint64_t>(currentDst) * bits, bits);
        if (i + 1 < count) {
            currentDst += inner.dstStep;
            advanceSeedPosition(pos, inner);
        }
    }
}

Tensor snapshotSeed(const Tensor& seed, const Shape& shape) {
    if (seed.shape().rank() != shape.rank())
        throw std::runtime_error("Periodic seed and logical shape must have equal rank.");
    const size_t count = shape.elementCount();
    for (size_t d = 0; d < shape.rank(); ++d) {
        if (count != 0 && seed.shape()[d] == 0)
            throw std::runtime_error("A nonempty periodic tensor requires positive periods.");
    }
    Tensor snapshot(seed.type(), seed.shape());
    // An empty logical tensor does not read the seed, even if the seed is nonempty.
    if (count != 0) snapshot.copyLogicalElementsFrom(seed);
    return snapshot;
}
}  // namespace

PeriodicInitialization::PeriodicInitialization(const Tensor& seedTile, Shape logicalShape)
    : m_seed(snapshotSeed(seedTile, logicalShape)), m_shape(std::move(logicalShape)) {}

ScalarType PeriodicInitialization::type() const {
    return m_seed.type();
}

const Shape& PeriodicInitialization::shape() const {
    return m_shape;
}

const Shape& PeriodicInitialization::periods() const {
    return m_seed.shape();
}

size_t PeriodicInitialization::seedStorageBytes() const {
    return m_seed.rawEncodedBackingStorage().size();
}

Tensor PeriodicInitialization::copySeedTile() const {
    return m_seed.deepCopy();
}

void PeriodicInitialization::fillInto(Tensor destination,
                                      std::span<const size_t> logicalOrigin) const {
    if (destination.type() != type())
        throw std::runtime_error("Periodic initialization requires matching encoded types.");
    const size_t rank = shape().rank();
    if (destination.shape().rank() != rank || logicalOrigin.size() != rank)
        throw std::runtime_error("Periodic region rank does not match the logical shape.");
    for (size_t d = 0; d < rank; ++d) {
        if (logicalOrigin[d] > shape()[d] || destination.shape()[d] > shape()[d] - logicalOrigin[d])
            throw std::runtime_error("Periodic region exceeds the logical shape.");
    }
    if (!detail::hasProvablyDistinctElementOffsets(destination.layout()))
        throw std::runtime_error("Periodic destination must have distinct element offsets.");

    const size_t totalElements = destination.elementCount();
    if (totalElements == 0) return;

    const uint16_t bits = scalarTypeInfo(type()).storageBits;
    const auto source = m_seed.rawEncodedBackingStorage();
    const auto target = destination.rawEncodedBackingStorage();
    if (rank == 0) {
        detail::preparedCopyBitRange(
            source, 0, target, detail::preparedBitOffset(type(), destination.layout().offset()),
            bits);
        return;
    }

    constexpr size_t inlineRankLimit = 8;
    std::array<AxisPlan, inlineRankLimit> inlineAxes{};
    std::vector<AxisPlan> heapAxes;
    std::span<AxisPlan> axes;
    if (rank <= inlineRankLimit) {
        axes = std::span<AxisPlan>(inlineAxes.data(), rank);
    } else {
        heapAxes.resize(rank);
        axes = std::span<AxisPlan>(heapAxes);
    }

    const Layout& dstLayout = destination.layout();
    const auto dstDims = destination.shape().dimensions();
    const auto dstStrides = dstLayout.strides();
    const auto seedDims = periods().dimensions();
    const auto seedStrides = m_seed.layout().strides();
    using UnsignedOffset = std::make_unsigned_t<ptrdiff_t>;
    UnsignedOffset minOffsetUnsigned = static_cast<UnsignedOffset>(dstLayout.offset());
    for (size_t d = 0; d < rank; ++d) {
        const size_t extent = dstDims[d];
        const size_t period = seedDims[d];
        const ptrdiff_t stride = dstStrides[d];
        const bool reverse = stride < 0;
        if (reverse) {
            minOffsetUnsigned +=
                static_cast<UnsignedOffset>(extent - 1) * static_cast<UnsignedOffset>(stride);
        }
        const size_t originMod = logicalOrigin[d] % period;
        axes[d] = AxisPlan{
            .extent = extent,
            .period = period,
            .dstStep = extent > 1 ? static_cast<size_t>(detail::strideMagnitude(stride)) : 0,
            .seedStride = static_cast<size_t>(seedStrides[d]),
            .seedStart = reverse ? addModulo(originMod, (extent - 1) % period, period) : originMod,
            .reverse = reverse,
        };
    }
    const size_t minDestinationOffset = static_cast<size_t>(minOffsetUnsigned);

    // Order active axes from largest to smallest destination stride and reverse
    // negative strides so flat indices advance monotonically in storage. Packed
    // OpenMP chunks can then align their boundaries to whole bytes.
    std::stable_sort(axes.begin(), axes.end(), [](const AxisPlan& left, const AxisPlan& right) {
        const bool leftSingleton = left.extent == 1;
        const bool rightSingleton = right.extent == 1;
        if (leftSingleton != rightSingleton) return leftSingleton;
        return left.dstStep > right.dstStep;
    });

    const AxisPlan& inner = axes[rank - 1];
    const auto elementOffsetAt = [&](size_t flatIndex) noexcept -> size_t {
        size_t offset = minDestinationOffset;
        for (size_t p = rank; p > 0; --p) {
            const AxisPlan& axis = axes[p - 1];
            offset += (flatIndex % axis.extent) * axis.dstStep;
            flatIndex /= axis.extent;
        }
        return offset;
    };
    const auto adjustBoundary = [&](size_t boundary) noexcept -> size_t {
        if (bits % 8 == 0 || boundary == 0 || boundary >= totalElements) return boundary;
        while (boundary < totalElements) {
            const uint64_t prevLastByte =
                (static_cast<uint64_t>(elementOffsetAt(boundary - 1)) * bits + bits - 1) / 8;
            const uint64_t nextFirstByte =
                (static_cast<uint64_t>(elementOffsetAt(boundary)) * bits) / 8;
            if (prevLastByte < nextFirstByte) break;
            ++boundary;
        }
        return boundary;
    };

    const size_t chunkCount = detail::parallelChunkCount(totalElements);
    detail::parallelForChunks(
        totalElements, chunkCount, [&](size_t, size_t begin, size_t end) noexcept {
            size_t first = chunkCount > 1 ? adjustBoundary(begin) : begin;
            const size_t pastLast = chunkCount > 1 ? adjustBoundary(end) : end;
            while (first < pastLast) {
                const size_t outerIndex = first / inner.extent;
                const size_t firstInner = first % inner.extent;
                const size_t count = std::min(inner.extent - firstInner, pastLast - first);
                size_t remaining = outerIndex;
                size_t dstBase = minDestinationOffset;
                size_t seedBase = 0;
                for (size_t p = rank - 1; p > 0; --p) {
                    const AxisPlan& axis = axes[p - 1];
                    const size_t u = remaining % axis.extent;
                    remaining /= axis.extent;
                    dstBase += u * axis.dstStep;
                    const size_t seedCoord =
                        axis.reverse ? subModulo(axis.seedStart, u % axis.period, axis.period)
                                     : addModulo(axis.seedStart, u % axis.period, axis.period);
                    seedBase += seedCoord * axis.seedStride;
                }
                const size_t dstOffset = dstBase + firstInner * inner.dstStep;
                const size_t innerStep = firstInner % inner.period;
                const size_t seedPos = inner.reverse
                                           ? subModulo(inner.seedStart, innerStep, inner.period)
                                           : addModulo(inner.seedStart, innerStep, inner.period);
                if (inner.dstStep == 1) {
                    if (bits % 8 == 0)
                        copyUnitStrideBytes(source, seedBase, inner, seedPos, target, dstOffset,
                                            count, bits / 8);
                    else
                        copyUnitStridePacked(source, seedBase, inner, seedPos, target, dstOffset,
                                             count, bits);
                } else {
                    copyStridedRun(source, seedBase, inner, seedPos, target, dstOffset, count,
                                   bits);
                }
                first += count;
            }
        });
}

void PeriodicInitialization::fillInto(Tensor destination) const {
    const size_t rank = shape().rank();
    std::array<size_t, 8> inlineOrigin{};
    if (rank <= inlineOrigin.size()) {
        fillInto(std::move(destination), std::span<const size_t>(inlineOrigin.data(), rank));
        return;
    }
    fillInto(std::move(destination), std::vector<size_t>(rank, 0));
}
}  // namespace roc::hostnumerics
