// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_fast_path.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "detail/comparison_common.hpp"
#include "detail/comparison_value.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics::detail {
namespace {
bool encodedBitRangesAreIdentical(std::span<const std::byte> observed,
                                  std::span<const std::byte> expected, uint64_t firstBit,
                                  uint64_t comparedBits) {
    if (firstBit > std::numeric_limits<uint64_t>::max() - comparedBits) return false;
    const uint64_t pastLastBit = firstBit + comparedBits;
    const uint64_t requiredBytes = pastLastBit / 8 + static_cast<uint64_t>(pastLastBit % 8 != 0);
    if (requiredBytes > observed.size() || requiredBytes > expected.size()) return false;

    const auto bitsEqual = [&](uint64_t bit) {
        const size_t byte = static_cast<size_t>(bit / 8);
        const unsigned mask = 1U << (bit % 8);
        return (std::to_integer<unsigned>(observed[byte]) & mask) ==
               (std::to_integer<unsigned>(expected[byte]) & mask);
    };
    while (comparedBits != 0 && firstBit % 8 != 0) {
        if (!bitsEqual(firstBit)) return false;
        ++firstBit;
        --comparedBits;
    }

    const size_t firstByte = static_cast<size_t>(firstBit / 8);
    const size_t comparedBytes = static_cast<size_t>(comparedBits / 8);
    if (comparedBytes != 0 &&
        std::memcmp(observed.data() + firstByte, expected.data() + firstByte, comparedBytes) != 0)
        return false;
    firstBit += static_cast<uint64_t>(comparedBytes) * 8;
    comparedBits -= static_cast<uint64_t>(comparedBytes) * 8;
    while (comparedBits != 0) {
        if (!bitsEqual(firstBit)) return false;
        ++firstBit;
        --comparedBits;
    }
    return true;
}

bool encodedValuesAreIdentical(const Tensor& observed, const Tensor& expected,
                               const ComparisonInvocation& options) {
    // This is only an early success test. A byte mismatch falls through to the numerical
    // comparison because different encodings can still compare equal (for example, signed zero).
    if (options.selection.size() != observed.elementCount() || observed.type() != expected.type() ||
        observed.layout() != expected.layout() ||
        (!options.equalNaNs && scalarTypeInfo(observed.type()).supportsNaN))
        return false;

    const size_t elementCount = observed.elementCount();
    if (elementCount == 0) return true;
    const uint64_t storageBits = scalarTypeInfo(observed.type()).storageBits;
    const auto observedStorage = observed.rawEncodedBackingStorage();
    const auto expectedStorage = expected.rawEncodedBackingStorage();

    if (hasProvablyDistinctElementOffsets(observed.layout())) {
        // elementCount is nonzero, so the layout addresses at least one element.
        const auto [firstElement, lastElement] = *elementBounds(observed.layout());
        if (firstElement >= 0 &&
            static_cast<uintmax_t>(lastElement - firstElement) + 1 == elementCount &&
            static_cast<uint64_t>(firstElement) <=
                std::numeric_limits<uint64_t>::max() / storageBits &&
            static_cast<uint64_t>(elementCount) <=
                std::numeric_limits<uint64_t>::max() / storageBits)
            return encodedBitRangesAreIdentical(observedStorage, expectedStorage,
                                                static_cast<uint64_t>(firstElement) * storageBits,
                                                static_cast<uint64_t>(elementCount) * storageBits);
    }

    const Shape& shape = observed.shape();
    size_t contiguousDimension = shape.rank();
    for (size_t dimension = 0; dimension < shape.rank(); ++dimension) {
        if ((observed.layout().stride(dimension) == 1 ||
             observed.layout().stride(dimension) == -1) &&
            (contiguousDimension == shape.rank() || shape[dimension] > shape[contiguousDimension]))
            contiguousDimension = dimension;
    }
    if (contiguousDimension == shape.rank()) return false;

    const size_t contiguousElements = shape[contiguousDimension];
    const size_t blockCount = elementCount / contiguousElements;
    std::vector<size_t> coordinates(shape.rank(), 0);
    for (size_t block = 0; block < blockCount; ++block) {
        size_t remaining = block;
        for (size_t dimension = 0; dimension < shape.rank(); ++dimension) {
            if (dimension == contiguousDimension) continue;
            coordinates[dimension] = remaining % shape[dimension];
            remaining /= shape[dimension];
        }
        ptrdiff_t firstElement = preparedElementOffset(observed.layout(), coordinates);
        if (observed.layout().stride(contiguousDimension) < 0)
            firstElement -= static_cast<ptrdiff_t>(contiguousElements - 1);
        if (firstElement < 0 ||
            static_cast<uint64_t>(firstElement) >
                std::numeric_limits<uint64_t>::max() / storageBits ||
            static_cast<uint64_t>(contiguousElements) >
                std::numeric_limits<uint64_t>::max() / storageBits ||
            !encodedBitRangesAreIdentical(observedStorage, expectedStorage,
                                          static_cast<uint64_t>(firstElement) * storageBits,
                                          static_cast<uint64_t>(contiguousElements) * storageBits))
            return false;
    }
    return true;
}

size_t countMismatches(const Tensor& observed, const Tensor& expected,
                       const ComparisonInvocation& options, MismatchCount mode,
                       const std::function<size_t(const OffsetRun<2>&)>& countRun) {
    const auto* range = options.selection.asRange();
    const size_t total = options.selection.size();
    if (range && total != 0) {
        const auto countRange = [&](size_t first, size_t last) {
            const size_t stop = last == total ? range->stop() : options.selection[last];
            const IndexRange block(options.selection[first], stop, range->stride());
            size_t mismatches = 0;
            forEachOffsetRun(std::array{&observed.layout(), &expected.layout()},
                             options.selection.order(), block,
                             [&](const OffsetRun<2>& run) { mismatches += countRun(run); });
            return mismatches;
        };
        constexpr size_t minimumElementsPerThread = 500'000;
        const size_t partitions = operationThreadCount(total, minimumElementsPerThread);
        const size_t mismatches = transformReduceParallelIndices(
            partitions, total, true, minimumElementsPerThread, size_t{0},
            [&](size_t partition) {
                auto [first, last] = evenlyPartitionedRange(total, partitions, partition);
                if (mode == MismatchCount::All) return countRange(first, last);
                // Test a block at a time so the inner count can still be vectorized.
                constexpr size_t blockSize = 4096;
                while (first < last) {
                    const size_t end = first + std::min(blockSize, last - first);
                    if (countRange(first, end) != 0) return size_t{1};
                    first = end;
                }
                return size_t{0};
            },
            std::plus<>{});
        return mode == MismatchCount::Any ? size_t(mismatches != 0) : mismatches;
    }
    size_t mismatches = 0;
    options.selection.forEachRun(std::array{&observed.layout(), &expected.layout()},
                                 [&](const OffsetRun<2>& run) {
                                     if (mode == MismatchCount::All || mismatches == 0)
                                         mismatches += countRun(run);
                                 });
    return mismatches;
}

template <typename Tag>
size_t countTypedMismatches(const Tensor& observed, const Tensor& expected,
                            const ComparisonInvocation& options, MismatchCount mode) {
    const auto observedStorage = observed.rawEncodedBackingStorage();
    const auto expectedStorage = expected.rawEncodedBackingStorage();
    const auto run = [&]<typename Predicate>(Predicate predicate) {
        const auto closeAt = [&](ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
            if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
                const auto observedValue =
                    loadComparisonValueKnown<Tag>(observedStorage, observedOffset);
                const auto expectedValue =
                    loadComparisonValueKnown<Tag>(expectedStorage, expectedOffset);
                if (options.complexComparisonMode == ComplexComparisonMode::Magnitude)
                    return compareComplexMagnitude(observedValue, expectedValue, options).close;
                return predicate(observedValue.real, expectedValue.real) &&
                       predicate(observedValue.imaginary, expectedValue.imaginary);
            } else {
                return predicate(loadComparisonScalar<Tag>(observedStorage, observedOffset),
                                 loadComparisonScalar<Tag>(expectedStorage, expectedOffset));
            }
        };
        return countMismatches(observed, expected, options, mode, [&](const OffsetRun<2>& run) {
            size_t mismatches = 0;
            run.forEach([&](size_t, ptrdiff_t a, ptrdiff_t b) { mismatches += !closeAt(a, b); });
            return mismatches;
        });
    };

    constexpr bool integral = isIntegralCategory(scalarTypeInfo(Tag::type).category);
    if ((integral || !options.equalNaNs) && zeroElementwiseTolerance(options))
        return run(
            [](auto observedValue, auto expectedValue) { return observedValue == expectedValue; });

    if constexpr (integral) {
        return run([&](auto a, auto b) {
            if (a == b) return true;
            const auto tolerance =
                elementwiseTolerance(integralMagnitude(a), integralMagnitude(b), options);
            return withinTolerance(integralDifference(a, b), tolerance,
                                   options.strictElementwiseTolerance);
        });
    } else {
        // Hoist the two common client policies out of the inner loop.
        using Model = ElementwiseToleranceModel;
        const bool single = options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32;
        if (!single && options.elementwiseToleranceModel == Model::ExpectedScaled &&
            !options.strictElementwiseTolerance)
            return run([&](auto a, auto b) {
                return floatingValuesClose<double>(a, b, options, Model::ExpectedScaled, false);
            });
        if (single && options.elementwiseToleranceModel == Model::SymmetricUnitScaled &&
            options.strictElementwiseTolerance)
            return run([&](auto a, auto b) {
                return floatingValuesClose<float>(a, b, options, Model::SymmetricUnitScaled, true);
            });
        return run([&](auto a, auto b) {
            return single ? floatingValuesClose<float>(a, b, options)
                          : floatingValuesClose<double>(a, b, options);
        });
    }
}
}  // namespace

std::optional<ComparisonReport> exactEncodedComparisonReport(const Tensor& observed,
                                                             const Tensor& expected,
                                                             const ComparisonInvocation& options) {
    // Exact encoded equality determines all-close and zero-distance ULP evidence without decoding.
    // Statistics, norms, and matching-element reports still require visiting the logical values.
    if (options.computeElementwiseStatistics || options.computeFrobenius ||
        options.reportMatchingElements || !encodedValuesAreIdentical(observed, expected, options))
        return std::nullopt;

    ComparisonReport result;
    result.compared = observed.elementCount();
    result.allCloseEvaluated = options.allClose;
    result.ulpEvaluated = options.maximumUlpTolerance.has_value();
    if (options.computeUlp) {
        const size_t componentsPerElement =
            scalarTypeInfo(observed.type()).category == ScalarCategory::Complex ? 2 : 1;
        result.ulpCompared = result.compared * componentsPerElement;
        if (options.maximumUlpTolerance) result.ulpPassed = 0.0 <= *options.maximumUlpTolerance;
    }
    return result;
}

size_t countAllCloseMismatches(const Tensor& observed, const Tensor& expected,
                               const ComparisonInvocation& options, MismatchCount mode) {
    return visitScalarType(observed.type(), [&]<typename Tag>() {
        return countTypedMismatches<Tag>(observed, expected, options, mode);
    });
}
}  // namespace roc::hostnumerics::detail
