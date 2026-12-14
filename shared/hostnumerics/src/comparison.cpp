// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <roc/hostnumerics/comparison.hpp>

#include "detail/comparison_accumulator.hpp"
#include "detail/comparison_common.hpp"
#include "detail/comparison_fast_path.hpp"
#include "detail/comparison_value.hpp"
#include "detail/index_iteration.hpp"
#include "detail/threading.hpp"

namespace roc::hostnumerics {
namespace {
template <typename Observe>
ComparisonReport accumulateComparison(const Tensor& observed, const Tensor& expected,
                                      const detail::ComparisonInvocation& options,
                                      Observe&& observe) {
    const size_t selectedCount = options.indicesCount;
    constexpr size_t minimumElementsPerThread = 500'000;
    // Keep norm accumulation serial so its rounding order is independent of the OpenMP runtime.
    // Complete selections can be partitioned into ordered logical ranges without materializing
    // indices; sparse selections retain their existing traversal.
    const int threadCount =
        options.indicesCount == observed.elementCount() && !options.computeFrobenius
            ? detail::operationThreadCount(selectedCount, minimumElementsPerThread)
            : 1;

    if (threadCount <= 1) {
        detail::ComparisonAccumulator accumulator(options, observed.shape());
        detail::forEachSelectedOffsetPair(
            observed.layout(), expected.layout(), options,
            [&](size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                observe(accumulator, logicalIndex, observedOffset, expectedOffset);
            });
        return accumulator.finish();
    }

    const size_t partitionCount = static_cast<size_t>(threadCount);
    std::vector<detail::ComparisonAccumulator> partials;
    partials.reserve(partitionCount);
    for (int thread = 0; thread < threadCount; ++thread)
        partials.emplace_back(options, observed.shape());

    detail::forEachParallelIndex(
        partitionCount, selectedCount, true, minimumElementsPerThread, [&](size_t partition) {
            const auto [firstSelected, pastLastSelected] =
                detail::evenlyPartitionedRange(selectedCount, partitionCount, partition);
            detail::forEachLayoutOffsetPairRange(
                observed.layout(), expected.layout(), options.indicesOrder, firstSelected,
                pastLastSelected,
                [&](size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                    observe(partials[partition], logicalIndex, observedOffset, expectedOffset);
                });
        });

    detail::ComparisonAccumulator accumulator(options, observed.shape());
    for (auto& partial : partials) accumulator.merge(std::move(partial));
    return accumulator.finish();
}
template <typename IntegerTag>
ComparisonReport compareIntegerAndFloating(const Tensor& observed, const Tensor& expected,
                                           const detail::ComparisonInvocation& options,
                                           bool integerObserved) {
    const Tensor& integer = integerObserved ? observed : expected;
    const Tensor& floating = integerObserved ? expected : observed;
    const auto integers = integer.rawEncodedBackingStorage();
    const auto floats = floating.rawEncodedBackingStorage();
    const auto readFloat = visitScalarType(
        floating.type(), []<typename Tag>() { return &detail::loadComparisonValueKnown<Tag>; });
    return accumulateComparison(
        observed, expected, options,
        [&](detail::ComparisonAccumulator& accumulator, size_t index, ptrdiff_t aOffset,
            ptrdiff_t bOffset) {
            const auto native = detail::loadComparisonScalar<IntegerTag>(
                integers, integerObserved ? aOffset : bOffset);
            const ComparisonValue intValue = detail::typedComparisonValue(native);
            const ComparisonValue floatValue =
                readFloat(floats, integerObserved ? bOffset : aOffset);
            const auto& a = integerObserved ? intValue : floatValue;
            const auto& b = integerObserved ? floatValue : intValue;
            double remainder = 0.0;
            if constexpr (IntegerTag::type == ScalarType::Int64 ||
                          IntegerTag::type == ScalarType::UInt64) {
                // Both 32-bit parts are exact in double, even when UInt64 maximum rounds to 2^64.
                constexpr int64_t radix = int64_t{1} << 32;
                const auto quotient = native / radix;
                const double high = static_cast<double>(quotient) * radix;
                remainder = (high - intValue.real) + static_cast<double>(native % radix);
            }
            if (remainder == 0.0 &&
                options.arithmeticPrecision == ComparisonArithmeticPrecision::Float64) {
                accumulator.observe(index, aOffset, bOffset, a, b);
                return;
            }
            const double difference =
                intValue.real == floatValue.real
                    ? std::abs(remainder)
                    : detail::mixedRealDifference(intValue.real, floatValue.real, remainder);
            const auto real = detail::compareComponent(a.real, b.real, options, difference);
            const long double intMagnitude = detail::integralMagnitude(native);
            const long double floatMagnitude = detail::valueMagnitude(floatValue);
            const double ulp =
                !options.computeUlp ? 0.0
                : integerObserved
                    ? detail::integerUlpDistance(floatValue.real, native, real.difference, options)
                    : detail::integerUlpDistance(native, floatValue.real, real.difference, options);
            const detail::ExactRealEvidence evidence{
                real, integerObserved ? intMagnitude : floatMagnitude,
                integerObserved ? floatMagnitude : intMagnitude, real.difference, ulp};
            accumulator.observe(index, aOffset, bOffset, a, b, std::nullopt, &evidence);
        });
}

template <typename Value>
using WidenedIntegralLoad = Value (*)(std::span<const std::byte>, ptrdiff_t);

template <typename Value, typename Tag>
Value loadWidenedIntegral(std::span<const std::byte> storage, ptrdiff_t offset) {
    return static_cast<Value>(detail::loadComparisonScalar<Tag>(storage, offset));
}

template <typename Value>
WidenedIntegralLoad<Value> widenedIntegralLoad(ScalarType type) {
    return visitScalarType(type, []<typename Tag>() -> WidenedIntegralLoad<Value> {
        if constexpr (detail::isIntegralCategory(scalarTypeInfo(Tag::type).category))
            return &loadWidenedIntegral<Value, Tag>;
        throw std::runtime_error("Unreachable non-integral comparison dispatch.");
    });
}

// Every integral value is exact as int64_t or uint64_t, so mixed integral types compare their
// widened values. This avoids instantiating the comparison loop for every pair of types.
template <typename ObservedValue, typename ExpectedValue>
ComparisonReport compareWidenedIntegrals(const Tensor& observed, const Tensor& expected,
                                         const detail::ComparisonInvocation& options) {
    const auto observedStorage = observed.rawEncodedBackingStorage();
    const auto expectedStorage = expected.rawEncodedBackingStorage();
    const auto loadObserved = widenedIntegralLoad<ObservedValue>(observed.type());
    const auto loadExpected = widenedIntegralLoad<ExpectedValue>(expected.type());
    return accumulateComparison(observed, expected, options,
                                [&](detail::ComparisonAccumulator& accumulator, size_t logicalIndex,
                                    ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                                    accumulator.observeIntegral(
                                        logicalIndex, observedOffset, expectedOffset,
                                        loadObserved(observedStorage, observedOffset),
                                        loadExpected(expectedStorage, expectedOffset));
                                });
}

ComparisonReport compareMixedIntegrals(const Tensor& observed, const Tensor& expected,
                                       const detail::ComparisonInvocation& options) {
    const bool observedSigned = scalarTypeInfo(observed.type()).isSigned;
    const bool expectedSigned = scalarTypeInfo(expected.type()).isSigned;
    if (observedSigned && expectedSigned)
        return compareWidenedIntegrals<int64_t, int64_t>(observed, expected, options);
    if (observedSigned)
        return compareWidenedIntegrals<int64_t, uint64_t>(observed, expected, options);
    if (expectedSigned)
        return compareWidenedIntegrals<uint64_t, int64_t>(observed, expected, options);
    return compareWidenedIntegrals<uint64_t, uint64_t>(observed, expected, options);
}
}  // namespace

ComparisonOptions nearComparisonOptions(double absoluteTolerance) {
    ComparisonOptions options;
    options.absoluteTolerance = absoluteTolerance;
    options.equalNaNs = true;
    return options;
}

ComparisonOptions allCloseComparisonOptions(double absoluteTolerance, double relativeTolerance,
                                            bool equalNaNs) {
    ComparisonOptions options;
    options.absoluteTolerance = absoluteTolerance;
    options.relativeTolerance = relativeTolerance;
    options.equalNaNs = equalNaNs;
    options.complexComparisonMode = ComplexComparisonMode::Magnitude;
    return options;
}

static ComparisonReport compareBound(const Tensor& observed, const Tensor& expected,
                                     const detail::ComparisonInvocation& options) {
    detail::validateComparisonOptions(options);
    if (observed.shape() != expected.shape())
        throw std::runtime_error("HostNumerics tensor comparison shape mismatch.");

    (void)detail::validatedIndexOrder(observed.shape().rank(), options.indicesOrder);
    const auto observedStorage = observed.rawEncodedBackingStorage();
    const auto expectedStorage = expected.rawEncodedBackingStorage();

    if (observed.type() == expected.type()) {
        if (const auto encoded = detail::exactEncodedComparisonReport(observed, expected, options))
            return *encoded;
    }

    if (observed.type() == expected.type() && detail::allCloseOnlyComparison(options)) {
        ComparisonReport result;
        result.allCloseEvaluated = true;
        result.compared = options.indicesCount;
        result.mismatches = detail::countAllCloseMismatches(observed, expected, options,
                                                            detail::MismatchCount::All);
        result.allClosePassed = result.mismatches == 0;
        const bool needsSamples = options.maxReportedMismatches != 0 &&
                                  (options.reportMatchingElements || result.mismatches != 0);
        if (!needsSamples) return result;

        detail::ComparisonInvocation detailed = options;
        detailed.computeElementwiseStatistics = true;
        return compareBound(observed, expected, detailed);
    }

    if (detail::isIntegralCategory(scalarTypeInfo(observed.type()).category) &&
        detail::isIntegralCategory(scalarTypeInfo(expected.type()).category)) {
        if (observed.type() != expected.type())
            return compareMixedIntegrals(observed, expected, options);
        return visitScalarType(observed.type(), [&]<typename Tag>() -> ComparisonReport {
            if constexpr (detail::isIntegralCategory(scalarTypeInfo(Tag::type).category)) {
                return accumulateComparison(
                    observed, expected, options,
                    [&](detail::ComparisonAccumulator& accumulator, size_t logicalIndex,
                        ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                        accumulator.observeIntegral(
                            logicalIndex, observedOffset, expectedOffset,
                            detail::loadComparisonScalar<Tag>(observedStorage, observedOffset),
                            detail::loadComparisonScalar<Tag>(expectedStorage, expectedOffset));
                    });
            }
            throw std::runtime_error("Unreachable non-integral comparison dispatch.");
        });
    } else if (observed.type() == expected.type()) {
        return visitScalarType(observed.type(), [&]<typename Tag>() {
            if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::FloatingPoint) {
                if (detail::frobeniusOnlyComparison(options))
                    return accumulateComparison(
                        observed, expected, options,
                        [&](detail::ComparisonAccumulator& accumulator, size_t,
                            ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                            accumulator.observeNorm(
                                detail::loadComparisonScalar<Tag>(observedStorage, observedOffset),
                                detail::loadComparisonScalar<Tag>(expectedStorage, expectedOffset));
                        });
            }
            return accumulateComparison(
                observed, expected, options,
                [&](detail::ComparisonAccumulator& accumulator, size_t logicalIndex,
                    ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                    if constexpr (scalarTypeInfo(Tag::type).category == ScalarCategory::Complex) {
                        const ComparisonValue observedValue =
                            detail::loadComparisonValueKnown<Tag>(observedStorage, observedOffset);
                        const ComparisonValue expectedValue =
                            detail::loadComparisonValueKnown<Tag>(expectedStorage, expectedOffset);
                        std::optional<bool> decision;
                        if (options.allClose) {
                            if (options.complexComparisonMode == ComplexComparisonMode::Magnitude)
                                decision.emplace(detail::compareComplexMagnitude(
                                                     observedValue, expectedValue, options)
                                                     .close);
                            else
                                decision.emplace(detail::valuesClose(observedValue.real,
                                                                     expectedValue.real, options) &&
                                                 detail::valuesClose(observedValue.imaginary,
                                                                     expectedValue.imaginary,
                                                                     options));
                        }
                        accumulator.observe(logicalIndex, observedOffset, expectedOffset,
                                            observedValue, expectedValue, decision);
                    } else {
                        const auto observedValue =
                            detail::loadComparisonScalar<Tag>(observedStorage, observedOffset);
                        const auto expectedValue =
                            detail::loadComparisonScalar<Tag>(expectedStorage, expectedOffset);
                        const std::optional<bool> decision =
                            options.allClose ? std::optional<bool>(detail::valuesCloseFast(
                                                   observedValue, expectedValue, options))
                                             : std::nullopt;
                        accumulator.observeReal(logicalIndex, observedOffset, expectedOffset,
                                                static_cast<double>(observedValue),
                                                static_cast<double>(expectedValue), decision);
                    }
                });
        });
    } else {
        const bool integerObserved =
            detail::isIntegralCategory(scalarTypeInfo(observed.type()).category);
        const ScalarType integerType = integerObserved ? observed.type() : expected.type();
        if (integerType == ScalarType::Int64 || integerType == ScalarType::UInt64 ||
            (options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32 &&
             detail::isIntegralCategory(scalarTypeInfo(integerType).category))) {
            return visitScalarType(integerType, [&]<typename Tag>() -> ComparisonReport {
                if constexpr (detail::isIntegralCategory(scalarTypeInfo(Tag::type).category))
                    return compareIntegerAndFloating<Tag>(observed, expected, options,
                                                          integerObserved);
                throw std::runtime_error("Unreachable non-integral comparison dispatch.");
            });
        }
        using Reader = ComparisonValue (*)(std::span<const std::byte>, ptrdiff_t);
        const Reader readObserved = visitScalarType(observed.type(), []<typename Tag>() -> Reader {
            return &detail::loadComparisonValueKnown<Tag>;
        });
        const Reader readExpected = visitScalarType(expected.type(), []<typename Tag>() -> Reader {
            return &detail::loadComparisonValueKnown<Tag>;
        });
        return accumulateComparison(
            observed, expected, options,
            [&](detail::ComparisonAccumulator& accumulator, size_t logicalIndex,
                ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                accumulator.observe(logicalIndex, observedOffset, expectedOffset,
                                    readObserved(observedStorage, observedOffset),
                                    readExpected(expectedStorage, expectedOffset));
            });
    }
}

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options) {
    return compare(observed, expected, options, IndexRange::all(observed.elementCount()),
                   Permutation::identity(observed.shape().rank()));
}
ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const IndexRange& range,
                         const Permutation& order) {
    return compareBound(observed, expected,
                        detail::ComparisonInvocation(options, observed.shape(), range, order));
}
ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const std::set<size_t>& indices,
                         const Permutation& order) {
    return compareBound(observed, expected,
                        detail::ComparisonInvocation(options, observed.shape(), indices, order));
}

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const IndexRange& indices,
                         LastDimensionFastest) {
    return compare(observed, expected, options, indices,
                   Permutation::identity(observed.shape().rank()));
}

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const std::set<size_t>& indices,
                         LastDimensionFastest) {
    return compare(observed, expected, options, indices,
                   Permutation::identity(observed.shape().rank()));
}

std::string formatComparisonReport(const ComparisonReport& report) {
    std::ostringstream output;
    output << std::setprecision(std::numeric_limits<double>::max_digits10) << "comparison "
           << (report.passed() ? "passed" : "failed") << ": " << report.mismatches << " of "
           << report.compared << " compared elements mismatched";
    for (const Mismatch& mismatch : report.reportedMismatches) {
        output << "\n  index " << mismatch.index << " [";
        for (size_t dimension = 0; dimension < mismatch.coordinates.size(); ++dimension) {
            if (dimension != 0) output << ", ";
            output << mismatch.coordinates[dimension];
        }
        output << "]: observed ";
        const bool complex = mismatch.observedImaginary != 0.0 ||
                             mismatch.expectedImaginary != 0.0 ||
                             !std::isfinite(mismatch.observedImaginary) ||
                             !std::isfinite(mismatch.expectedImaginary);
        if (complex)
            output << '(' << mismatch.observed << ", " << mismatch.observedImaginary << ')';
        else
            output << mismatch.observed;
        output << ", expected ";
        if (complex)
            output << '(' << mismatch.expected << ", " << mismatch.expectedImaginary << ')';
        else
            output << mismatch.expected;
        output << ", absolute difference " << mismatch.absoluteDifference << ", tolerance "
               << mismatch.tolerance;
    }
    if (report.mismatches > report.reportedMismatches.size())
        output << "\n  " << report.mismatches - report.reportedMismatches.size()
               << " additional mismatches not shown";
    return output.str();
}

std::optional<ComparisonTolerance> findAllCloseTolerance(const Tensor& observed,
                                                         const Tensor& expected,
                                                         std::span<const double> absoluteCandidates,
                                                         std::span<const double> relativeCandidates,
                                                         ComparisonOptions options) {
    return findAllCloseTolerance(observed, expected, absoluteCandidates, relativeCandidates,
                                 options, IndexRange::all(observed.elementCount()),
                                 Permutation::identity(observed.shape().rank()));
}

template <typename Indices>
static std::optional<ComparisonTolerance> findTolerance(
    const Tensor& observed, const Tensor& expected, std::span<const double> absoluteCandidates,
    std::span<const double> relativeCandidates, ComparisonOptions options, const Indices& indices,
    const Permutation& order) {
    if (absoluteCandidates.empty() || relativeCandidates.empty()) return std::nullopt;
    detail::ComparisonInvocation invocation(options, observed.shape(), indices, order);
    detail::validateComparisonOptions(invocation);
    const bool onlyAllClose = observed.type() == expected.type() &&
                              observed.shape() == expected.shape() &&
                              detail::allCloseOnlyComparison(invocation);
    if (onlyAllClose && detail::exactEncodedComparisonReport(observed, expected, invocation))
        return ComparisonTolerance{absoluteCandidates.front(), relativeCandidates.front()};
    const auto passesCandidate = [&] {
        if (!onlyAllClose) return compareBound(observed, expected, invocation).passed();
        return detail::countAllCloseMismatches(observed, expected, invocation,
                                               detail::MismatchCount::Any) == 0;
    };
    for (double absolute : absoluteCandidates) {
        for (double relative : relativeCandidates) {
            invocation.absoluteTolerance = absolute;
            invocation.relativeTolerance = relative;
            if (passesCandidate()) return ComparisonTolerance{absolute, relative};
        }
    }
    return std::nullopt;
}

std::optional<ComparisonTolerance> findAllCloseTolerance(
    const Tensor& observed, const Tensor& expected, std::span<const double> absoluteCandidates,
    std::span<const double> relativeCandidates, ComparisonOptions options,
    const IndexRange& indices, const Permutation& order) {
    return findTolerance(observed, expected, absoluteCandidates, relativeCandidates, options,
                         indices, order);
}

std::optional<ComparisonTolerance> findAllCloseTolerance(
    const Tensor& observed, const Tensor& expected, std::span<const double> absoluteCandidates,
    std::span<const double> relativeCandidates, ComparisonOptions options,
    const std::set<size_t>& indices, const Permutation& order) {
    return findTolerance(observed, expected, absoluteCandidates, relativeCandidates, options,
                         indices, order);
}
}  // namespace roc::hostnumerics
