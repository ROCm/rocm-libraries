// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/comparison.hpp>

#include "detail/comparison_value.hpp"
#include "detail/index_iteration.hpp"
#include "detail/layout_analysis.hpp"

namespace roc::hostnumerics {
namespace {
template <typename Tag, typename Value>
bool isUnwrittenSentinelValue(const Value& value) {
    constexpr auto& info = scalarTypeInfo(Tag::type);
    if constexpr (info.category == ScalarCategory::FloatingPoint)
        return info.supportsInfinity ? std::isinf(value) : std::isnan(value);
    else if constexpr (info.category == ScalarCategory::Complex)
        return std::isinf(value.real()) && std::isinf(value.imag());
    else if constexpr (Tag::type == ScalarType::Int4)
        return value == -8;
    else if constexpr (info.category == ScalarCategory::SignedInteger)
        return value == std::numeric_limits<Value>::lowest();
    else if constexpr (info.category == ScalarCategory::UnsignedInteger)
        return value == std::numeric_limits<Value>::max();
    else
        return false;
}

void validateSentinelInput(ScalarType type, std::span<const std::byte> storage, size_t firstElement,
                           size_t elementCount,
                           std::optional<std::span<const std::byte>> encoding) {
    if (!isConcreteScalarType(type))
        throw std::runtime_error("Sentinel scalar type has no storage.");
    const size_t storageBits = scalarTypeInfo(type).storageBits;
    if (firstElement > std::numeric_limits<size_t>::max() - elementCount)
        throw std::runtime_error("Sentinel element range overflows.");

    const size_t endElement = firstElement + elementCount;
    if (endElement != 0 &&
        endElement - 1 > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
        throw std::runtime_error("Sentinel element range exceeds supported element offsets.");
    if (endElement != 0 && storageBits > std::numeric_limits<size_t>::max() / endElement)
        throw std::runtime_error("Sentinel element range overflows.");

    const size_t requiredBits = endElement * storageBits;
    const size_t requiredBytes = requiredBits / 8 + static_cast<size_t>(requiredBits % 8 != 0);
    if (requiredBytes > storage.size())
        throw std::runtime_error("Sentinel storage is too small for the requested element range.");

    if (encoding && encoding->size() != (storageBits + 7u) / 8u)
        throw std::runtime_error("Sentinel encoding must contain one scalar.");
}

template <typename VisitIndices>
SentinelReport scanSentinels(ScalarType type, std::span<const std::byte> storage,
                             SentinelRegion region, size_t maxReported, size_t maxElements,
                             std::optional<std::span<const std::byte>> encoding,
                             VisitIndices&& visitIndices) {
    SentinelReport report;
    report.reportedMismatches.reserve(std::min(maxReported, maxElements));
    const auto recordMismatch = [&](size_t index, auto sample) {
        ++report.mismatches;
        if (report.reportedMismatches.size() < maxReported)
            report.reportedMismatches.push_back({region, index, sample()});
    };
    if (!encoding) {
        visitScalarType(type, [&]<typename Tag>() {
            report.checked = visitIndices([&](size_t index) {
                const auto observed =
                    detail::loadComparisonScalar<Tag>(storage, static_cast<ptrdiff_t>(index));
                if (!isUnwrittenSentinelValue<Tag>(observed))
                    recordMismatch(index, [&] { return detail::typedComparisonValue(observed); });
            });
        });
        return report;
    }

    const auto read = visitScalarType(
        type, []<typename Tag>() { return &detail::loadComparisonValueKnown<Tag>; });
    const auto scan = [&](auto matches) {
        report.checked = visitIndices([&](size_t index) {
            if (!matches(index))
                recordMismatch(index, [&] { return read(storage, static_cast<ptrdiff_t>(index)); });
        });
    };
    const auto bits = scalarTypeInfo(type).storageBits;
    if (bits < 8) {
        const auto expected = std::to_integer<unsigned>(encoding->front()) & ((1u << bits) - 1);
        scan([&](size_t index) {
            return detail::readPackedCode(storage, index * bits, bits) == expected;
        });
    } else if (bits == 8) {
        const auto expected = encoding->front();
        scan([&](size_t index) { return storage[index] == expected; });
    } else {
        const auto expected = *encoding;
        scan([&](size_t index) {
            return std::memcmp(storage.data() + index * expected.size(), expected.data(),
                               expected.size()) == 0;
        });
    }
    return report;
}
}  // namespace

SentinelReport checkUnwrittenSentinel(ScalarType type, std::span<const std::byte> storage,
                                      size_t firstElement, size_t elementCount,
                                      SentinelRegion region, size_t maxReportedMismatches) {
    return checkUnwrittenSentinel(type, storage, firstElement, elementCount, region,
                                  maxReportedMismatches, std::nullopt);
}

SentinelReport checkUnwrittenSentinel(ScalarType type, std::span<const std::byte> storage,
                                      size_t firstElement, size_t elementCount,
                                      SentinelRegion region, size_t maxReportedMismatches,
                                      std::optional<std::span<const std::byte>> expectedEncoding) {
    validateSentinelInput(type, storage, firstElement, elementCount, expectedEncoding);
    return scanSentinels(type, storage, region, maxReportedMismatches, elementCount,
                         expectedEncoding, [&](auto inspect) {
                             for (size_t index = 0; index < elementCount; ++index)
                                 inspect(firstElement + index);
                             return elementCount;
                         });
}

SentinelReport checkUnusedTensorStorage(const Tensor& logicalTensor, size_t allocatedElements,
                                        SentinelRegion region, size_t maxReportedMismatches) {
    return checkUnusedTensorStorage(logicalTensor, allocatedElements, region, maxReportedMismatches,
                                    std::nullopt);
}

SentinelReport checkUnusedTensorStorage(
    const Tensor& logicalTensor, size_t allocatedElements, SentinelRegion region,
    size_t maxReportedMismatches, std::optional<std::span<const std::byte>> expectedEncoding) {
    const auto& layout = logicalTensor.layout();
    validateSentinelInput(logicalTensor.type(), logicalTensor.rawEncodedBackingStorage(), 0,
                          allocatedElements, expectedEncoding);
    const auto result = layout.getElementBounds();
    if (!result) throw std::runtime_error(result.error().message());
    const auto& bounds = *result;
    if (bounds && (bounds->lowest < 0 || static_cast<size_t>(bounds->highest) >= allocatedElements))
        throw std::runtime_error("Logical tensor addresses outside allocated storage.");
    // Distinct, in-range offsets cover the allocation when their counts agree.
    if (logicalTensor.elementCount() == allocatedElements &&
        detail::hasProvablyDistinctElementOffsets(layout))
        return {};
    std::vector<bool> used(allocatedElements, false);
    layout.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(layout.shape().elementCount()),
        [&](size_t, std::span<const size_t> coordinates) {
            used[static_cast<size_t>(detail::preparedElementOffset(layout, coordinates))] = true;
        });

    return scanSentinels(logicalTensor.type(), logicalTensor.rawEncodedBackingStorage(), region,
                         maxReportedMismatches, allocatedElements, expectedEncoding,
                         [&](auto inspect) {
                             size_t checked = 0;
                             for (size_t index = 0; index < allocatedElements; ++index) {
                                 if (used[index]) continue;
                                 ++checked;
                                 inspect(index);
                             }
                             return checked;
                         });
}
}  // namespace roc::hostnumerics
