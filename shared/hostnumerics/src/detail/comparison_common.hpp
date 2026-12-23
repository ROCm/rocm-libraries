// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Internal comparison implementation shared by the compiled runtime engine.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/comparison.hpp>

#include "index_selection.hpp"
#include "layout_iteration.hpp"

namespace roc::hostnumerics {
namespace detail {
constexpr bool isIntegralCategory(ScalarCategory category) {
    return category == ScalarCategory::Boolean || category == ScalarCategory::SignedInteger ||
           category == ScalarCategory::UnsignedInteger;
}

struct ComparisonInvocation : ComparisonOptions {
    template <typename Indices>
    ComparisonInvocation(const ComparisonOptions& options, const Shape& shape,
                         const Indices& indices, const Permutation& order)
        : ComparisonOptions(options), selection(shape, indices, order) {}
    IndexSelection selection;
};

void validateComparisonOptions(const ComparisonOptions& options);
bool allCloseOnlyComparison(const ComparisonOptions& options);

inline bool zeroElementwiseTolerance(const ComparisonOptions& options) {
    return options.absoluteTolerance == 0.0 && options.relativeTolerance == 0.0;
}

inline bool frobeniusOnlyComparison(const ComparisonOptions& options) {
    return options.computeFrobenius && !options.allClose && !options.computeElementwiseStatistics &&
           !options.computeUlp && !options.reportMatchingElements;
}

template <typename T>
uintmax_t unsignedIntegralMagnitude(T value) {
    static_assert(std::is_integral_v<T>);
    if constexpr (std::is_same_v<T, bool>) {
        return value ? 1 : 0;
    } else if constexpr (std::is_unsigned_v<T>) {
        return static_cast<uintmax_t>(value);
    } else {
        using Unsigned = std::make_unsigned_t<T>;
        const Unsigned magnitude =
            value < 0 ? static_cast<Unsigned>(-(value + 1)) + 1 : static_cast<Unsigned>(value);
        return static_cast<uintmax_t>(magnitude);
    }
}

template <typename T>
long double integralMagnitude(T value) {
    return static_cast<long double>(unsignedIntegralMagnitude(value));
}

template <typename Observed, typename Expected>
long double integralDifference(Observed observed, Expected expected) {
    static_assert(std::is_integral_v<Observed> && std::is_integral_v<Expected>);
    const bool observedNegative = [&] {
        if constexpr (std::is_signed_v<Observed>)
            return observed < 0;
        else
            return false;
    }();
    const bool expectedNegative = [&] {
        if constexpr (std::is_signed_v<Expected>)
            return expected < 0;
        else
            return false;
    }();
    const uintmax_t observedMagnitude = unsignedIntegralMagnitude(observed);
    const uintmax_t expectedMagnitude = unsignedIntegralMagnitude(expected);

    if (observedNegative == expectedNegative) {
        const uintmax_t difference = observedMagnitude >= expectedMagnitude
                                         ? observedMagnitude - expectedMagnitude
                                         : expectedMagnitude - observedMagnitude;
        return static_cast<long double>(difference);
    }

    if (expectedMagnitude <= std::numeric_limits<uintmax_t>::max() - observedMagnitude)
        return static_cast<long double>(observedMagnitude + expectedMagnitude);
    return static_cast<long double>(observedMagnitude) +
           static_cast<long double>(expectedMagnitude);
}

template <typename Arithmetic>
Arithmetic elementwiseTolerance(Arithmetic observedMagnitude, Arithmetic expectedMagnitude,
                                const ComparisonOptions& options, ElementwiseToleranceModel model) {
    const Arithmetic absolute = static_cast<Arithmetic>(options.absoluteTolerance);
    const Arithmetic relative = static_cast<Arithmetic>(options.relativeTolerance);
    if (model == ElementwiseToleranceModel::SymmetricUnitScaled)
        return absolute + relative * (observedMagnitude + expectedMagnitude + Arithmetic{1});
    return absolute + relative * expectedMagnitude;
}

template <typename Arithmetic>
Arithmetic elementwiseTolerance(Arithmetic observedMagnitude, Arithmetic expectedMagnitude,
                                const ComparisonOptions& options) {
    return elementwiseTolerance(observedMagnitude, expectedMagnitude, options,
                                options.elementwiseToleranceModel);
}

template <typename Arithmetic>
bool withinTolerance(Arithmetic difference, Arithmetic tolerance, bool strict) {
    return strict ? difference < tolerance : difference <= tolerance;
}

// Compare in storage precision first. Reducing the arithmetic precision can make
// distinct finite components equal, or overflow both of them to the same infinity.
template <typename Arithmetic, typename Value>
bool floatingValuesClose(Value observed, Value expected, const ComparisonOptions& options,
                         ElementwiseToleranceModel model, bool strict) {
    if (observed == expected) return true;
    if (std::isnan(observed) || std::isnan(expected))
        return options.equalNaNs && std::isnan(observed) && std::isnan(expected);
    const Arithmetic a = static_cast<Arithmetic>(observed);
    const Arithmetic b = static_cast<Arithmetic>(expected);
    if (std::isinf(a) || std::isinf(b)) return false;
    if constexpr (std::is_same_v<Arithmetic, float>) {
        if (!strict && zeroElementwiseTolerance(options)) return false;
    }
    const Arithmetic tolerance = elementwiseTolerance(std::abs(a), std::abs(b), options, model);
    return withinTolerance(std::abs(a - b), tolerance, strict);
}

template <typename Arithmetic, typename Value>
bool floatingValuesClose(Value observed, Value expected, const ComparisonOptions& options) {
    return floatingValuesClose<Arithmetic>(observed, expected, options,
                                           options.elementwiseToleranceModel,
                                           options.strictElementwiseTolerance);
}

struct ComponentResult {
    bool close = false;
    bool matchedNaN = false;
    bool matchedInfinity = false;
    bool nonFiniteMismatch = false;
    double difference = 0.0;
    double tolerance = 0.0;
    double relativeDifference = 0.0;
};

ComponentResult compareComponent(double observed, double expected, const ComparisonOptions& options,
                                 std::optional<double> realDifference = std::nullopt);
ComponentResult compareComplexMagnitude(const ComparisonValue& observed,
                                        const ComparisonValue& expected,
                                        const ComparisonOptions& options,
                                        std::optional<double> realDifference = std::nullopt);

template <typename Function>
void forEachSelectedRun(const Layout& observedLayout, const Layout& expectedLayout,
                        const ComparisonInvocation& invocation, Function&& function) {
    if (observedLayout.shape() != expectedLayout.shape())
        throw std::runtime_error("Comparison offset traversal shape mismatch.");
    const Shape& shape = observedLayout.shape();
    const size_t count = invocation.selection.size();
    if (count == 0) return;
    if (const auto start = invocation.selection.contiguousStart()) {
        forEachLayoutOffsetPairRunRange(observedLayout, expectedLayout,
                                        invocation.selection.order(), *start, *start + count,
                                        std::forward<Function>(function));
        return;
    }
    invocation.selection.forEachCoordinate(
        shape, [&](size_t index, std::span<const size_t> coordinates) {
            function(OffsetPairRun{index,
                                   {preparedElementOffset(observedLayout, coordinates), 0},
                                   {preparedElementOffset(expectedLayout, coordinates), 0},
                                   1});
        });
}

}  // namespace detail
}  // namespace roc::hostnumerics
