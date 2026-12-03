// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace roc::hostnumerics::detail {
ScaledMagnitude complexMagnitude(long double real, long double imaginary) {
    if constexpr (longDoubleSquaresBinary64) {
        return {std::sqrt(real * real + imaginary * imaginary), 0};
    } else {
        const long double largest = std::max(std::abs(real), std::abs(imaginary));
        if (largest == 0.0L) return {};
        const int exponent = std::ilogb(largest);
        return {std::hypot(std::ldexp(real, -exponent), std::ldexp(imaginary, -exponent)),
                exponent};
    }
}

ScaledMagnitude differenceMagnitude(const ComparisonValue& observed,
                                    const ComparisonValue& expected) {
    if constexpr (longDoubleSquaresBinary64) {
        return complexMagnitude(static_cast<long double>(observed.real) - expected.real,
                                static_cast<long double>(observed.imaginary) - expected.imaginary);
    } else {
        // Subtract after scaling the largest operand to [1, 2). Only components that are
        // negligible beside it lose precision.
        const double largest =
            std::max({std::abs(observed.real), std::abs(expected.real),
                      std::abs(observed.imaginary), std::abs(expected.imaginary)});
        if (largest == 0.0) return {};
        const int exponent = std::ilogb(largest);
        const ScaledMagnitude scaled = complexMagnitude(
            std::ldexp(observed.real, -exponent) - std::ldexp(expected.real, -exponent),
            std::ldexp(observed.imaginary, -exponent) - std::ldexp(expected.imaginary, -exponent));
        return {scaled.value, scaled.exponent + exponent};
    }
}

void SquareSum::add(ScaledMagnitude magnitude) {
    if constexpr (longDoubleSquaresBinary64) {
        // Magnitudes are unscaled with extended long double.
        m_squares += magnitude.value * magnitude.value;
        m_largeMaximum = std::max(m_largeMaximum, magnitude.value);
        return;
    }
    const long double unscaled = std::ldexp(magnitude.value, magnitude.exponent);
    if (unscaled >= largeTerm) {
        const long double scaled = std::ldexp(magnitude.value, magnitude.exponent - scaleExponent);
        m_largeSquares += scaled * scaled;
        m_largeMaximum = std::max(m_largeMaximum, scaled);
    } else if (unscaled != 0.0L && unscaled < smallestDirect) {
        const long double scaled = std::ldexp(magnitude.value, magnitude.exponent + scaleExponent);
        m_smallSquares += scaled * scaled;
        m_smallMaximum = std::max(m_smallMaximum, scaled);
    } else {
        addDirect(unscaled);
    }
}

void SquareSum::setInfinite() {
    m_squares = m_largeSquares = m_largeMaximum = std::numeric_limits<long double>::infinity();
    m_maximum = std::numeric_limits<double>::infinity();
}

void SquareSum::merge(const SquareSum& other) {
    m_squares += other.m_squares;
    m_maximum = std::max(m_maximum, other.m_maximum);
    m_largeSquares += other.m_largeSquares;
    m_smallSquares += other.m_smallSquares;
    m_largeMaximum = std::max(m_largeMaximum, other.m_largeMaximum);
    m_smallMaximum = std::max(m_smallMaximum, other.m_smallMaximum);
}

ScaledMagnitude SquareSum::norm() const {
    if constexpr (longDoubleSquaresBinary64) return {std::sqrt(m_squares), 0};
    // Fold the smaller sums into the largest nonzero one. Where scaling underflows, those terms
    // are negligible.
    if (m_largeSquares != 0.0L)
        return {std::sqrt(m_largeSquares + std::ldexp(m_squares, -2 * scaleExponent)),
                scaleExponent};
    if (m_squares != 0.0L)
        return {std::sqrt(m_squares + std::ldexp(m_smallSquares, -2 * scaleExponent)), 0};
    return {std::sqrt(m_smallSquares), -scaleExponent};
}

ScaledMagnitude SquareSum::maximum() const {
    if constexpr (longDoubleSquaresBinary64)
        return {std::max(static_cast<long double>(m_maximum), m_largeMaximum), 0};
    if (m_largeMaximum != 0.0L) return {m_largeMaximum, scaleExponent};
    if (m_maximum != 0.0) return {m_maximum, 0};
    return {m_smallMaximum, -scaleExponent};
}

ComparisonAccumulator::ComparisonAccumulator(const ComparisonInvocation& options,
                                             const Shape& shape)
    : m_options(options), m_shape(&shape), m_indexOrder(Permutation(options.indicesOrder)) {
    m_result.allCloseEvaluated = m_options.allClose;
    m_result.frobeniusEvaluated = m_options.relativeFrobeniusTolerance.has_value();
    m_result.ulpEvaluated = m_options.maximumUlpTolerance.has_value();
    m_result.reportedMismatches.reserve(m_options.maxReportedMismatches);
    if (m_options.reportMatchingElements)
        m_result.reportedComparisons.reserve(m_options.maxReportedMismatches);
}

void ComparisonAccumulator::observeReal(size_t logicalIndex, ptrdiff_t observedOffset,
                                        ptrdiff_t expectedOffset, double observed, double expected,
                                        std::optional<bool> allCloseDecision,
                                        const ExactRealEvidence* exactEvidence) {
    ++m_result.compared;
    // ULP-only validation does not need the general elementwise or norm evidence. Most entries in
    // a passing numerical result are exactly equal, so count those directly and calculate a ULP
    // distance only for the exceptional values.
    if (!m_options.allClose && !m_options.computeElementwiseStatistics &&
        !m_options.computeFrobenius && m_options.computeUlp && !m_options.reportMatchingElements) {
        if ((exactEvidence ? exactEvidence->difference == 0.0L : observed == expected) ||
            (m_options.equalNaNs && std::isnan(observed) && std::isnan(expected)))
            ++m_result.ulpCompared;
        else
            accumulateUlp(expected, observed, exactEvidence);
        return;
    }
    m_sawNonFinite = m_sawNonFinite || !std::isfinite(observed) || !std::isfinite(expected);
    if ((!allCloseDecision || *allCloseDecision) &&
        (exactEvidence ? exactEvidence->difference == 0.0L : observed == expected) &&
        !m_options.computeFrobenius && !m_options.computeUlp && !m_options.reportMatchingElements) {
        if (m_options.computeElementwiseStatistics)
            m_result.matchedInfinities += static_cast<size_t>(std::isinf(observed));
        return;
    }

    --m_result.compared;
    observe(logicalIndex, observedOffset, expectedOffset, ComparisonValue{observed, 0.0, false},
            ComparisonValue{expected, 0.0, false}, allCloseDecision, exactEvidence);
}

void ComparisonAccumulator::observe(size_t logicalIndex, ptrdiff_t observedOffset,
                                    ptrdiff_t expectedOffset, const ComparisonValue& observed,
                                    const ComparisonValue& expected,
                                    std::optional<bool> allCloseDecision,
                                    const ExactRealEvidence* exactEvidence) {
    ++m_result.compared;
    m_sawNonFinite = m_sawNonFinite || !std::isfinite(observed.real) ||
                     !std::isfinite(expected.real) ||
                     (observed.complex && !std::isfinite(observed.imaginary)) ||
                     (expected.complex && !std::isfinite(expected.imaginary));

    const bool complexValue = observed.complex || expected.complex;
    const bool exactReal =
        exactEvidence ? exactEvidence->difference == 0.0L : observed.real == expected.real;
    const bool exactImaginary = !complexValue || observed.imaginary == expected.imaginary;
    if ((!allCloseDecision || *allCloseDecision) && exactReal && exactImaginary &&
        !m_options.reportMatchingElements) {
        if (m_options.computeFrobenius && std::isfinite(observed.real) &&
            (!complexValue || std::isfinite(observed.imaginary))) {
            if (complexValue) {
                const ScaledMagnitude magnitude =
                    complexMagnitude(expected.real, expected.imaginary);
                m_observedNorm.add(magnitude);
                m_expectedNorm.add(magnitude);
            } else {
                const long double magnitude =
                    exactEvidence ? exactEvidence->expectedMagnitude : std::abs(expected.real);
                accumulateRealNorms(expected.real, expected.real, magnitude, magnitude, 0.0L);
            }
        }
        if (m_options.computeUlp) m_result.ulpCompared += complexValue ? 2 : 1;
        if (m_options.computeElementwiseStatistics) {
            if (complexValue &&
                m_options.complexComparisonMode == ComplexComparisonMode::Magnitude) {
                m_result.matchedInfinities += static_cast<size_t>(std::isinf(observed.real) ||
                                                                  std::isinf(observed.imaginary));
            } else {
                m_result.matchedInfinities += static_cast<size_t>(std::isinf(observed.real));
                if (complexValue)
                    m_result.matchedInfinities +=
                        static_cast<size_t>(std::isinf(observed.imaginary));
            }
        }
        return;
    }

    const ComponentResult real = exactEvidence != nullptr
                                     ? exactEvidence->component
                                     : compareComponent(observed.real, expected.real, m_options);
    const ComponentResult imaginary =
        complexValue
            ? compareComponent(
                  observed.imaginary, expected.imaginary, m_options,
                  exactEvidence ? std::optional(std::abs(observed.imaginary - expected.imaginary))
                                : std::nullopt)
            : ComponentResult{.close = true};
    const bool magnitudeMode =
        complexValue && m_options.complexComparisonMode == ComplexComparisonMode::Magnitude;
    const ComponentResult magnitude =
        magnitudeMode
            ? compareComplexMagnitude(observed, expected, m_options,
                                      exactEvidence ? std::optional(real.difference) : std::nullopt)
            : ComponentResult{.close = true};

    const bool close =
        allCloseDecision.value_or(magnitudeMode ? magnitude.close : real.close && imaginary.close);
    const bool nonFiniteMismatch = magnitudeMode
                                       ? magnitude.nonFiniteMismatch
                                       : real.nonFiniteMismatch || imaginary.nonFiniteMismatch;

    if (m_options.computeElementwiseStatistics) {
        if (magnitudeMode) {
            m_result.matchedNaNs += static_cast<size_t>(magnitude.matchedNaN);
            m_result.matchedInfinities += static_cast<size_t>(magnitude.matchedInfinity);
        } else {
            m_result.matchedNaNs +=
                static_cast<size_t>(real.matchedNaN) + static_cast<size_t>(imaginary.matchedNaN);
            m_result.matchedInfinities += static_cast<size_t>(real.matchedInfinity) +
                                          static_cast<size_t>(imaginary.matchedInfinity);
        }
        m_result.nonFiniteMismatches += nonFiniteMismatch;
    }

    double difference =
        magnitudeMode
            ? magnitude.difference
            : (complexValue ? std::hypot(real.difference, imaginary.difference) : real.difference);
    if (nonFiniteMismatch) difference = std::numeric_limits<double>::infinity();

    if (m_options.computeElementwiseStatistics || m_options.computeFrobenius)
        m_result.maxAbsoluteDifference = std::max(m_result.maxAbsoluteDifference, difference);

    if (m_options.computeElementwiseStatistics) {
        if (magnitudeMode) {
            m_result.maxRelativeDifference =
                std::max(m_result.maxRelativeDifference, magnitude.relativeDifference);
        } else {
            m_result.maxRelativeDifference =
                std::max({m_result.maxRelativeDifference, real.relativeDifference,
                          imaginary.relativeDifference});
        }
    }

    if (m_options.computeFrobenius) {
        const bool realFinite = std::isfinite(observed.real) && std::isfinite(expected.real);
        const bool imaginaryFinite =
            complexValue && std::isfinite(observed.imaginary) && std::isfinite(expected.imaginary);
        if (nonFiniteMismatch) {
            m_differenceNorm.setInfinite();
        } else if (realFinite && !complexValue) {
            const long double observedMagnitude = exactEvidence != nullptr
                                                      ? exactEvidence->observedMagnitude
                                                      : std::abs(observed.real);
            const long double expectedMagnitude = exactEvidence != nullptr
                                                      ? exactEvidence->expectedMagnitude
                                                      : std::abs(expected.real);
            const long double differenceMagnitude =
                exactEvidence != nullptr ? exactEvidence->difference : difference;
            accumulateRealNorms(observed.real, expected.real, observedMagnitude, expectedMagnitude,
                                differenceMagnitude);
        } else if (realFinite && imaginaryFinite) {
            // Complex magnitudes come from the components, because double hypot can overflow or
            // round to a subnormal. An integer operand has an exact real difference.
            m_observedNorm.add(complexMagnitude(observed.real, observed.imaginary));
            m_expectedNorm.add(complexMagnitude(expected.real, expected.imaginary));
            m_differenceNorm.add(exactEvidence != nullptr
                                     ? complexMagnitude(exactEvidence->difference,
                                                        observed.imaginary - expected.imaginary)
                                     : differenceMagnitude(observed, expected));
        } else if (complexValue && !magnitudeMode) {
            // A matching non-finite component excludes the value from the norms. The difference
            // of its finite component still counts toward the maximum difference.
            const ComparisonValue finiteObserved{realFinite ? observed.real : 0.0,
                                                 imaginaryFinite ? observed.imaginary : 0.0, true};
            const ComparisonValue finiteExpected{realFinite ? expected.real : 0.0,
                                                 imaginaryFinite ? expected.imaginary : 0.0, true};
            m_excludedDifference =
                larger(m_excludedDifference, differenceMagnitude(finiteObserved, finiteExpected));
        }
    }

    if (m_options.computeUlp) {
        if (real.matchedNaN || real.matchedInfinity)
            ++m_result.ulpCompared;
        else
            accumulateUlp(expected.real, observed.real, exactEvidence);
        if (complexValue) {
            if (imaginary.matchedNaN || imaginary.matchedInfinity)
                ++m_result.ulpCompared;
            else
                accumulateUlp(expected.imaginary, observed.imaginary);
        }
    }

    const bool reportComparison =
        m_options.reportMatchingElements &&
        m_result.reportedComparisons.size() < m_options.maxReportedMismatches;
    const bool reportMismatch =
        m_options.allClose && !close &&
        m_result.reportedMismatches.size() < m_options.maxReportedMismatches;
    if (reportComparison || reportMismatch) {
        std::vector<size_t> coordinates = m_shape->coordinates(logicalIndex, m_indexOrder);
        const Mismatch sample{
            logicalIndex,
            std::move(coordinates),
            observedOffset,
            expectedOffset,
            observed.real,
            expected.real,
            observed.imaginary,
            expected.imaginary,
            difference,
            magnitudeMode ? magnitude.tolerance : std::max(real.tolerance, imaginary.tolerance),
            close,
        };
        if (reportComparison) m_result.reportedComparisons.push_back(sample);
        if (reportMismatch) m_result.reportedMismatches.push_back(sample);
    }

    if (m_options.allClose && !close) ++m_result.mismatches;
}

void ComparisonAccumulator::merge(ComparisonAccumulator&& other) {
    m_result.compared += other.m_result.compared;
    m_result.mismatches += other.m_result.mismatches;
    m_result.matchedNaNs += other.m_result.matchedNaNs;
    m_result.matchedInfinities += other.m_result.matchedInfinities;
    m_result.nonFiniteMismatches += other.m_result.nonFiniteMismatches;
    m_result.maxAbsoluteDifference =
        std::max(m_result.maxAbsoluteDifference, other.m_result.maxAbsoluteDifference);
    m_result.maxRelativeDifference =
        std::max(m_result.maxRelativeDifference, other.m_result.maxRelativeDifference);
    m_result.maximumUlp = std::max(m_result.maximumUlp, other.m_result.maximumUlp);
    m_result.sumUlp += other.m_result.sumUlp;
    m_result.ulpCompared += other.m_result.ulpCompared;
    m_differenceNorm.merge(other.m_differenceNorm);
    m_observedNorm.merge(other.m_observedNorm);
    m_expectedNorm.merge(other.m_expectedNorm);
    m_excludedDifference = larger(m_excludedDifference, other.m_excludedDifference);
    m_sawNonFinite = m_sawNonFinite || other.m_sawNonFinite;

    const auto appendSamples = [&](std::vector<Mismatch>& destination,
                                   std::vector<Mismatch>& source) {
        for (Mismatch& sample : source) {
            if (destination.size() >= m_options.maxReportedMismatches) break;
            destination.push_back(std::move(sample));
        }
    };
    appendSamples(m_result.reportedMismatches, other.m_result.reportedMismatches);
    appendSamples(m_result.reportedComparisons, other.m_result.reportedComparisons);
}

ComparisonReport ComparisonAccumulator::finish() {
    m_result.allClosePassed = !m_options.allClose || m_result.mismatches == 0;
    if (m_options.computeFrobenius) {
        // Relative errors use the unrounded magnitudes, which stay finite where an absolute
        // magnitude rounds to infinity or to a subnormal.
        const ScaledMagnitude differenceNorm = m_differenceNorm.norm();
        const ScaledMagnitude expectedNorm = m_expectedNorm.norm();
        const ScaledMagnitude maximumDifference =
            larger(m_differenceNorm.maximum(), m_excludedDifference);
        const ScaledMagnitude maximumExpected = m_expectedNorm.maximum();
        m_result.frobeniusDifference = differenceNorm.rounded();
        m_result.frobeniusObserved = m_observedNorm.norm().rounded();
        m_result.frobeniusExpected = expectedNorm.rounded();
        m_result.maxAbsoluteDifference =
            std::max(m_result.maxAbsoluteDifference, maximumDifference.rounded());
        m_result.maximumObservedMagnitude = m_observedNorm.maximum().rounded();
        m_result.maximumExpectedMagnitude = maximumExpected.rounded();
        if (m_options.nonFiniteValuesInvalidateRelativeNorms && m_sawNonFinite) {
            m_result.relativeFrobeniusError = std::numeric_limits<double>::quiet_NaN();
            m_result.relativeMaximumError = std::numeric_limits<double>::quiet_NaN();
        } else if (expectedNorm.value == 0.0L) {
            m_result.relativeFrobeniusError =
                differenceNorm.value == 0.0L
                    ? (m_options.zeroExpectedNormIsNaN ? std::numeric_limits<double>::quiet_NaN()
                                                       : 0.0)
                    : std::numeric_limits<double>::infinity();
            m_result.relativeMaximumError =
                maximumDifference.value == 0.0L
                    ? (m_options.zeroExpectedNormIsNaN ? std::numeric_limits<double>::quiet_NaN()
                                                       : 0.0)
                    : std::numeric_limits<double>::infinity();
        } else {
            m_result.relativeFrobeniusError = ratio(differenceNorm, expectedNorm);
            m_result.relativeMaximumError = ratio(maximumDifference, maximumExpected);
        }
    }
    if (m_options.relativeFrobeniusTolerance)
        m_result.frobeniusPassed =
            m_result.relativeFrobeniusError <= *m_options.relativeFrobeniusTolerance;

    if (m_result.ulpCompared != 0)
        m_result.averageUlp = m_result.sumUlp / static_cast<double>(m_result.ulpCompared);
    if (m_options.maximumUlpTolerance)
        m_result.ulpPassed = m_result.maximumUlp <= *m_options.maximumUlpTolerance;
    return std::move(m_result);
}

void ComparisonAccumulator::accumulateRealNormsOutOfRange(double observed, double expected,
                                                          long double observedMagnitude,
                                                          long double expectedMagnitude,
                                                          long double difference) {
    m_observedNorm.add({observedMagnitude, 0});
    m_expectedNorm.add({expectedMagnitude, 0});
    m_differenceNorm.add(std::isfinite(difference)
                             ? ScaledMagnitude{difference, 0}
                             : differenceMagnitude(ComparisonValue{observed, 0.0, false},
                                                   ComparisonValue{expected, 0.0, false}));
}

void ComparisonAccumulator::observeNormOutOfRange(double observed, double expected) {
    if (std::isfinite(observed) && std::isfinite(expected)) {
        accumulateRealNormsOutOfRange(observed, expected, std::abs(observed), std::abs(expected),
                                      std::abs(observed - expected));
        return;
    }
    m_sawNonFinite = true;
    const bool matchedNaNs = m_options.equalNaNs && std::isnan(observed) && std::isnan(expected);
    if (observed != expected && !matchedNaNs) m_differenceNorm.setInfinite();
}

void ComparisonAccumulator::accumulateUlpDistance(double distance) {
    m_result.maximumUlp = std::max(m_result.maximumUlp, distance);
    m_result.sumUlp += distance;
    ++m_result.ulpCompared;
}

void ComparisonAccumulator::accumulateUlp(double exact, double approximation,
                                          const ExactRealEvidence* evidence) {
    const double distance =
        evidence ? evidence->ulpDistance
                 : ulpDistanceForType(exact, approximation, *m_options.ulpType, m_options.ulpMode);
    accumulateUlpDistance(distance);
}
}  // namespace roc::hostnumerics::detail
