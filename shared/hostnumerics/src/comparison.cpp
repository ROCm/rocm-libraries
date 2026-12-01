// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "detail/comparison_accumulator.hpp"
#include "detail/comparison_common.hpp"
#include "detail/comparison_fast_path.hpp"
#include "detail/comparison_iteration.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/runtime_tensor_io.hpp"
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

int ulpMantissaBits(ScalarType type) {
    const auto& info = scalarTypeInfo(type);
    if (info.category == ScalarCategory::SignedInteger ||
        info.category == ScalarCategory::UnsignedInteger ||
        info.category == ScalarCategory::Boolean)
        return 0;
    return info.mantissaBits;
}

double ulpDistance(double exact, double approximation, int mantissaBits) {
    if (exact == approximation) return 0.0;
    if (!std::isfinite(exact) || !std::isfinite(approximation))
        return std::numeric_limits<double>::infinity();

    int exponent = 0;
    const double mantissa = std::frexp(exact, &exponent);
    if (std::abs(mantissa) == 0.5) --exponent;

    const double ulpSize = std::ldexp(1.0, exponent - mantissaBits);
    if (ulpSize == 0.0) return std::numeric_limits<double>::infinity();
    return std::abs(exact - approximation) / ulpSize;
}

double encodedUlpDistance(double exact, double approximation, ScalarType type) {
    return detail::encodedUlpDistance(exact, approximation, type);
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
        result.mismatches = visitScalarType(observed.type(), [&]<typename Tag>() {
            return detail::countAllCloseMismatches<Tag>(observed, expected, options,
                                                        detail::MismatchCount::All);
        });
        result.allClosePassed = result.mismatches == 0;
        const bool needsSamples = options.maxReportedMismatches != 0 &&
                                  (options.reportMatchingElements || result.mismatches != 0);
        if (!needsSamples) return result;

        detail::ComparisonInvocation detailed = options;
        detailed.computeElementwiseStatistics = true;
        return compareBound(observed, expected, detailed);
    }

    const auto integerCategory = [](ScalarCategory category) {
        return category == ScalarCategory::Boolean || category == ScalarCategory::SignedInteger ||
               category == ScalarCategory::UnsignedInteger;
    };
    if (integerCategory(scalarTypeInfo(observed.type()).category) &&
        integerCategory(scalarTypeInfo(expected.type()).category)) {
        return visitScalarType(observed.type(), [&]<typename ObservedTag>() -> ComparisonReport {
            return visitScalarType(
                expected.type(), [&]<typename ExpectedTag>() -> ComparisonReport {
                    constexpr ScalarCategory observedCategory =
                        scalarTypeInfo(ObservedTag::type).category;
                    constexpr ScalarCategory expectedCategory =
                        scalarTypeInfo(ExpectedTag::type).category;
                    if constexpr ((observedCategory == ScalarCategory::Boolean ||
                                   observedCategory == ScalarCategory::SignedInteger ||
                                   observedCategory == ScalarCategory::UnsignedInteger) &&
                                  (expectedCategory == ScalarCategory::Boolean ||
                                   expectedCategory == ScalarCategory::SignedInteger ||
                                   expectedCategory == ScalarCategory::UnsignedInteger)) {
                        return accumulateComparison(
                            observed, expected, options,
                            [&](detail::ComparisonAccumulator& accumulator, size_t logicalIndex,
                                ptrdiff_t observedOffset, ptrdiff_t expectedOffset) {
                                accumulator.observeIntegral(
                                    logicalIndex, observedOffset, expectedOffset,
                                    detail::loadComparisonScalar<ObservedTag>(observedStorage,
                                                                              observedOffset),
                                    detail::loadComparisonScalar<ExpectedTag>(expectedStorage,
                                                                              expectedOffset));
                            });
                    }
                    throw std::runtime_error("Unreachable non-integral comparison dispatch.");
                });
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
        return visitScalarType(observed.type(), [&]<typename Tag>() {
            return detail::countAllCloseMismatches<Tag>(observed, expected, invocation,
                                                        detail::MismatchCount::Any) == 0;
        });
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

SentinelReport checkUnwrittenSentinel(ScalarType type, std::span<const std::byte> storage,
                                      size_t firstElement, size_t elementCount,
                                      SentinelRegion region, size_t maxReportedMismatches) {
    detail::validateSentinelRange(type, storage, firstElement, elementCount);

    SentinelReport result;
    result.checked = elementCount;
    result.reportedMismatches.reserve(std::min(maxReportedMismatches, elementCount));
    const auto load = scalarTypeInfo(type).category == ScalarCategory::Complex
                          ? detail::runtimeLoadFunction<std::complex<double>>(type)
                          : nullptr;
    const auto loadReal = load == nullptr ? detail::runtimeLoadFunction<double>(type) : nullptr;
    for (size_t index = 0; index < elementCount; ++index) {
        const ptrdiff_t offset = static_cast<ptrdiff_t>(firstElement + index);
        const ComparisonValue value = load != nullptr
                                          ? detail::typedComparisonValue(load(storage, offset))
                                          : detail::typedComparisonValue(loadReal(storage, offset));
        if (!detail::isUnwrittenSentinelValue(type, value)) {
            ++result.mismatches;
            if (result.reportedMismatches.size() < maxReportedMismatches)
                result.reportedMismatches.push_back({region, static_cast<size_t>(offset), value});
        }
    }
    return result;
}

SentinelReport checkUnusedTensorStorage(const Tensor& logicalTensor, size_t allocatedElements,
                                        SentinelRegion region, size_t maxReportedMismatches) {
    const auto& layout = logicalTensor.layout();
    detail::validateSentinelRange(logicalTensor.type(), logicalTensor.rawEncodedBackingStorage(), 0,
                                  allocatedElements);
    const auto bounds = detail::elementBounds(layout);
    if (bounds && (bounds->lowest < 0 || static_cast<size_t>(bounds->highest) >= allocatedElements))
        throw std::runtime_error("Logical tensor addresses outside allocated storage.");
    std::vector<bool> used(allocatedElements, false);
    layout.shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(layout.shape().elementCount()),
        [&](size_t, std::span<const size_t> coordinates) {
            used[static_cast<size_t>(detail::preparedElementOffset(layout, coordinates))] = true;
        });

    SentinelReport result;
    result.reportedMismatches.reserve(maxReportedMismatches);
    const auto storage = logicalTensor.rawEncodedBackingStorage();
    const auto type = logicalTensor.type();
    const auto load = scalarTypeInfo(type).category == ScalarCategory::Complex
                          ? detail::runtimeLoadFunction<std::complex<double>>(type)
                          : nullptr;
    const auto loadReal = load == nullptr ? detail::runtimeLoadFunction<double>(type) : nullptr;
    for (size_t index = 0; index < allocatedElements; ++index) {
        if (used[index]) continue;
        ++result.checked;
        const auto offset = static_cast<ptrdiff_t>(index);
        const auto value = load != nullptr
                               ? detail::typedComparisonValue(load(storage, offset))
                               : detail::typedComparisonValue(loadReal(storage, offset));
        if (!detail::isUnwrittenSentinelValue(type, value)) {
            ++result.mismatches;
            if (result.reportedMismatches.size() < maxReportedMismatches)
                result.reportedMismatches.push_back({region, index, value});
        }
    }
    return result;
}
}  // namespace roc::hostnumerics
