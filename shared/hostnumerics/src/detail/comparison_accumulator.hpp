// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <type_traits>

#include "comparison_common.hpp"
#include "comparison_metrics.hpp"
#include "comparison_value.hpp"

namespace roc::hostnumerics::detail {
// Whether long double can square and sum any finite binary64 magnitude without overflow or
// underflow, as with x87 extended precision. Where long double is binary64, as with MSVC,
// SquareSum scales magnitudes outside a fixed range instead.
inline constexpr bool longDoubleSquaresBinary64 =
    std::numeric_limits<long double>::max_exponent >=
        2 * std::numeric_limits<double>::max_exponent + 2 + std::numeric_limits<size_t>::digits &&
    std::numeric_limits<long double>::min_exponent <=
        2 * (std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits);

// A nonnegative magnitude value * 2^exponent. With binary64 long double the exponent lets a
// magnitude exceed DBL_MAX or keep full precision below DBL_MIN. Otherwise it is zero.
struct ScaledMagnitude {
    long double value = 0.0L;
    int exponent = 0;

    double rounded() const {
        return static_cast<double>(std::ldexp(value, exponent));
    }
};

// numerator / denominator rounded once to double. The denominator must be nonzero.
inline double ratio(ScaledMagnitude numerator, ScaledMagnitude denominator) {
    return static_cast<double>(
        std::ldexp(numerator.value / denominator.value, numerator.exponent - denominator.exponent));
}

inline ScaledMagnitude larger(ScaledMagnitude left, ScaledMagnitude right) {
    return right.value == 0.0L || ratio(left, right) >= 1.0 ? left : right;
}

// |real + i * imaginary| for finite components, without intermediate overflow or underflow.
ScaledMagnitude complexMagnitude(long double real, long double imaginary);
// |observed - expected| for finite values whose difference can exceed the range of double.
ScaledMagnitude differenceMagnitude(const ComparisonValue& observed,
                                    const ComparisonValue& expected);

// The sum of squares and the largest term of one Frobenius norm, kept in the order the terms
// arrive. Ordinary terms take the inline addDirect path. With binary64 long double, add() keeps
// terms at either end of the range in sums scaled by 2^-600 and 2^600, as in Blue's algorithm.
class SquareSum {
   public:
    // With binary64 long double, terms of at least largeTerm or below smallestDirect are summed
    // after scaling by 2^-scaleExponent or 2^scaleExponent. Squares of the remaining terms are
    // normal and many can be summed before overflow.
    static constexpr long double largeTerm = 0x1p486L;
    static constexpr long double smallestDirect = 0x1p-511L;
    static constexpr int scaleExponent = 600;

    // Whether addDirect can take the nonnegative magnitude. Every integer magnitude fits.
    template <typename Magnitude>
    static bool fitsDirectly(Magnitude magnitude) {
        if constexpr (longDoubleSquaresBinary64)
            return magnitude <= std::numeric_limits<double>::max();
        else
            return magnitude == 0 || (magnitude >= smallestDirect && magnitude < largeTerm);
    }

    void addDirect(long double magnitude) {
        m_squares += magnitude * magnitude;
        m_maximum = std::max(m_maximum, static_cast<double>(magnitude));
    }
    void add(ScaledMagnitude magnitude) {
        if constexpr (longDoubleSquaresBinary64) {
            // Magnitudes are unscaled with extended long double.
            m_squares += magnitude.value * magnitude.value;
            m_largeMaximum = std::max(m_largeMaximum, magnitude.value);
        } else {
            addScaled(magnitude);
        }
    }
    void setInfinite() {
        m_squares = m_largeSquares = m_largeMaximum = std::numeric_limits<long double>::infinity();
        m_maximum = std::numeric_limits<double>::infinity();
    }
    void merge(const SquareSum& other);

    ScaledMagnitude norm() const;
    ScaledMagnitude maximum() const;

   private:
    void addScaled(ScaledMagnitude magnitude);

    long double m_squares = 0.0L;
    double m_maximum = 0.0;
    // Terms from add(). With extended long double add() sums into m_squares, and m_largeMaximum
    // holds its largest term. Otherwise these hold the scaled large and small terms.
    long double m_largeSquares = 0.0L;
    long double m_smallSquares = 0.0L;
    long double m_largeMaximum = 0.0L;
    long double m_smallMaximum = 0.0L;
};

class ComparisonAccumulator {
   public:
    ComparisonAccumulator(const ComparisonInvocation& options, const Shape& shape);

    void observeReal(size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset,
                     double observed, double expected,
                     const ExactRealEvidence* exactEvidence = nullptr);

    template <typename Tag>
    void observeNorms(OffsetPairRun run, std::span<const std::byte> observedStorage,
                      std::span<const std::byte> expectedStorage) {
        m_result.compared += run.count;
        for (size_t i = 0; i < run.count; ++i) {
            const double observed = loadComparisonScalar<Tag>(observedStorage, run.first[i]);
            const double expected = loadComparisonScalar<Tag>(expectedStorage, run.second[i]);
            // A finite difference implies finite operands, which extended long double can square.
            const double difference = std::abs(observed - expected);
            if (SquareSum::fitsDirectly(difference) &&
                (longDoubleSquaresBinary64 || (SquareSum::fitsDirectly(std::abs(observed)) &&
                                               SquareSum::fitsDirectly(std::abs(expected))))) {
                m_observedNorm.addDirect(std::abs(observed));
                m_expectedNorm.addDirect(std::abs(expected));
                m_differenceNorm.addDirect(difference);
                continue;
            }
            if (!std::isfinite(observed) || !std::isfinite(expected)) {
                m_sawNonFinite = true;
                const bool matchedNaNs =
                    m_options.equalNaNs && std::isnan(observed) && std::isnan(expected);
                if (observed != expected && !matchedNaNs) m_differenceNorm.setInfinite();
                continue;
            }
            // With extended long double, only a difference beyond the range of double reaches here.
            // It is handled inline because a call in the norm-only loop, even on this rare path,
            // stops the compiler from keeping the loop's pointers and counter in registers.
            if constexpr (longDoubleSquaresBinary64) {
                m_observedNorm.addDirect(std::abs(observed));
                m_expectedNorm.addDirect(std::abs(expected));
                m_differenceNorm.add({std::abs(static_cast<long double>(observed) - expected), 0});
            } else {
                accumulateRealNormsOutOfRange(observed, expected, std::abs(observed),
                                              std::abs(expected), difference);
            }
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
            m_observedNorm.addDirect(observedMagnitude);
            m_expectedNorm.addDirect(expectedMagnitude);
            m_differenceNorm.addDirect(difference);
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
                    static_cast<double>(expected), &exactEvidence);
    }

    void observe(size_t logicalIndex, ptrdiff_t observedOffset, ptrdiff_t expectedOffset,
                 const ComparisonValue& observed, const ComparisonValue& expected,
                 const ExactRealEvidence* exactEvidence = nullptr);

    void merge(ComparisonAccumulator&& other);

    ComparisonReport finish();

   private:
    // Adds finite real operands, given their magnitudes and the magnitude of their difference.
    // A difference computed in double overflows when the operands have opposite signs and
    // sufficiently large magnitudes. That rare case recomputes it from the operands.
    template <typename Magnitude>
    void accumulateRealNorms(double observed, double expected, Magnitude observedMagnitude,
                             Magnitude expectedMagnitude, Magnitude differenceMagnitude) {
        if (SquareSum::fitsDirectly(observedMagnitude) &&
            SquareSum::fitsDirectly(expectedMagnitude) &&
            SquareSum::fitsDirectly(differenceMagnitude)) {
            m_observedNorm.addDirect(observedMagnitude);
            m_expectedNorm.addDirect(expectedMagnitude);
            m_differenceNorm.addDirect(differenceMagnitude);
            return;
        }
        accumulateRealNormsOutOfRange(observed, expected, observedMagnitude, expectedMagnitude,
                                      differenceMagnitude);
    }
    void accumulateRealNormsOutOfRange(double observed, double expected,
                                       long double observedMagnitude, long double expectedMagnitude,
                                       long double difference);
    void accumulateUlpDistance(double distance);
    void accumulateUlp(double exact, double approximation,
                       const ExactRealEvidence* evidence = nullptr);

    ComparisonOptions m_options;
    const Shape* m_shape = nullptr;
    Permutation m_indexOrder;
    ComparisonReport m_result;
    SquareSum m_differenceNorm;
    SquareSum m_observedNorm;
    SquareSum m_expectedNorm;
    // The largest difference of values excluded from the norms by a matching non-finite component.
    ScaledMagnitude m_excludedDifference;
    bool m_sawNonFinite = false;
};
}  // namespace roc::hostnumerics::detail
