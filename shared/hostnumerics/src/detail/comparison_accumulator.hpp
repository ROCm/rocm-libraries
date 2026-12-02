// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

#include "comparison_common.hpp"
#include "comparison_metrics.hpp"

namespace roc::hostnumerics::detail {
class ComparisonAccumulator {
   public:
    ComparisonAccumulator(const ComparisonInvocation& options, const Shape& shape);

    void observeReal(size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset,
                     double observed, double expected,
                     std::optional<bool> allCloseDecision = std::nullopt,
                     const ExactRealEvidence* exactEvidence = nullptr);

    void observeNorm(double observed, double expected) {
        ++m_result.compared;
        if (std::isfinite(observed) && std::isfinite(expected)) {
            accumulateFrobenius(std::abs(observed), std::abs(expected),
                                std::abs(observed - expected));
            return;
        }
        m_sawNonFinite = true;
        const bool matchedNaNs =
            m_options.equalNaNs && std::isnan(observed) && std::isnan(expected);
        if (observed != expected && !matchedNaNs) {
            m_result.maxAbsoluteDifference = std::numeric_limits<double>::infinity();
            m_differenceSquares = std::numeric_limits<long double>::infinity();
        }
    }

    template <typename Observed, typename Expected>
    void observeIntegral(size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset,
                         Observed observed, Expected expected) {
        static_assert(std::is_integral_v<Observed> && std::is_integral_v<Expected>);
        const long double observedMagnitude = integralMagnitude(observed);
        const long double expectedMagnitude = integralMagnitude(expected);
        const long double difference = integralDifference(observed, expected);
        if (frobeniusOnlyComparison(m_options)) {
            ++m_result.compared;
            accumulateFrobenius(observedMagnitude, expectedMagnitude, difference);
            return;
        }
        const long double tolerance =
            elementwiseTolerance(observedMagnitude, expectedMagnitude, m_options);

        ComponentResult component;
        component.difference = static_cast<double>(difference);
        component.tolerance = static_cast<double>(tolerance);
        component.relativeDifference =
            expectedMagnitude == 0.0L
                ? (difference == 0.0L ? 0.0 : std::numeric_limits<double>::infinity())
                : static_cast<double>(difference / expectedMagnitude);
        component.close = integralValuesEqual(observed, expected) ||
                          (m_options.strictElementwiseTolerance ? difference < tolerance
                                                                : difference <= tolerance);
        const ExactRealEvidence exactEvidence{
            component,
            observedMagnitude,
            expectedMagnitude,
            difference,
            m_options.computeUlp
                ? integerUlpDistance(expected, observed, component.difference, m_options)
                : 0.0,
        };
        observeReal(logicalIndex, observedOffset, expectedOffset, static_cast<double>(observed),
                    static_cast<double>(expected),
                    m_options.allClose ? std::optional<bool>(component.close) : std::nullopt,
                    &exactEvidence);
    }

    void observe(size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset,
                 const ComparisonValue& observed, const ComparisonValue& expected,
                 std::optional<bool> allCloseDecision = std::nullopt,
                 const ExactRealEvidence* exactEvidence = nullptr);

    void merge(ComparisonAccumulator&& other);

    ComparisonReport finish();

   private:
    void accumulateFrobenius(long double observedMagnitude, long double expectedMagnitude,
                             long double differenceMagnitude) {
        m_result.maxAbsoluteDifference =
            std::max(m_result.maxAbsoluteDifference, static_cast<double>(differenceMagnitude));
        m_result.maximumObservedMagnitude =
            std::max(m_result.maximumObservedMagnitude, static_cast<double>(observedMagnitude));
        m_result.maximumExpectedMagnitude =
            std::max(m_result.maximumExpectedMagnitude, static_cast<double>(expectedMagnitude));
        m_observedSquares += observedMagnitude * observedMagnitude;
        m_expectedSquares += expectedMagnitude * expectedMagnitude;
        m_differenceSquares += differenceMagnitude * differenceMagnitude;
    }
    void accumulateUlpDistance(double distance);
    void accumulateUlp(double exact, double approximation,
                       const ExactRealEvidence* evidence = nullptr);

    ComparisonOptions m_options;
    const Shape* m_shape = nullptr;
    Permutation m_indexOrder;
    ComparisonReport m_result;
    long double m_differenceSquares = 0.0;
    long double m_observedSquares = 0.0;
    long double m_expectedSquares = 0.0;
    bool m_sawNonFinite = false;
};
}  // namespace roc::hostnumerics::detail
