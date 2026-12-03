// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_common.hpp"

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace roc::hostnumerics::detail {
void validateComparisonOptions(const ComparisonOptions& options) {
    if (options.relativeFrobeniusTolerance && !options.computeFrobenius)
        throw std::runtime_error("A relative Frobenius tolerance requires Frobenius evidence.");
    if (options.maximumUlpTolerance && !options.computeUlp)
        throw std::runtime_error("A maximum ULP tolerance requires ULP evidence.");
    if (options.computeUlp && !options.ulpType)
        throw std::runtime_error("ULP evidence requires an explicit scalar type.");
    if (options.ulpType && !isConcreteScalarType(*options.ulpType))
        throw std::runtime_error("ULP scalar type must be a concrete scalar type.");
}

bool allCloseOnlyComparison(const ComparisonOptions& options) {
    return options.allClose && !options.computeElementwiseStatistics && !options.computeFrobenius &&
           !options.computeUlp && !options.relativeFrobeniusTolerance &&
           !options.maximumUlpTolerance;
}

ComponentResult compareComponent(double observed, double expected, const ComparisonOptions& options,
                                 std::optional<double> realDifference) {
    ComponentResult result;

    if (std::isnan(observed) || std::isnan(expected)) {
        result.matchedNaN = options.equalNaNs && std::isnan(observed) && std::isnan(expected);
        result.close = result.matchedNaN;
        result.nonFiniteMismatch = !result.close;
        result.difference = result.close ? 0.0 : std::numeric_limits<double>::infinity();
        result.relativeDifference = result.difference;
        return result;
    }

    if (std::isinf(observed) || std::isinf(expected)) {
        result.matchedInfinity = observed == expected;
        result.close = result.matchedInfinity;
        result.nonFiniteMismatch = !result.close;
        result.difference = result.close ? 0.0 : std::numeric_limits<double>::infinity();
        result.relativeDifference = result.difference;
        return result;
    }

    result.difference = realDifference.value_or(std::abs(observed - expected));
    // Norm and ULP evidence do not use finite elementwise tolerances or relative differences.
    // Reporting still needs both, even when the all-close criterion is disabled.
    if (!options.allClose && !options.computeElementwiseStatistics &&
        !options.reportMatchingElements)
        return result;
    if (options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32)
        result.tolerance = elementwiseTolerance(static_cast<float>(std::abs(observed)),
                                                static_cast<float>(std::abs(expected)), options);
    else
        result.tolerance = elementwiseTolerance(std::abs(observed), std::abs(expected), options);
    result.relativeDifference =
        expected == 0.0 ? (result.difference == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                        : result.difference / std::abs(expected);
    if (!realDifference && options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32) {
        result.close = valuesCloseFast(observed, expected, options);
    } else {
        const double comparedDifference =
            options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32
                ? static_cast<float>(result.difference)
                : result.difference;
        result.close = result.difference == 0.0 || ((!realDifference || result.tolerance != 0.0) &&
                                                    (options.strictElementwiseTolerance
                                                         ? comparedDifference < result.tolerance
                                                         : comparedDifference <= result.tolerance));
    }
    return result;
}

ComponentResult compareComplexMagnitude(const ComparisonValue& observed,
                                        const ComparisonValue& expected,
                                        const ComparisonOptions& options,
                                        std::optional<double> realDifference) {
    ComponentResult result;
    const bool observedNaN = std::isnan(observed.real) || std::isnan(observed.imaginary);
    const bool expectedNaN = std::isnan(expected.real) || std::isnan(expected.imaginary);
    if (observedNaN || expectedNaN) {
        result.matchedNaN = options.equalNaNs && observedNaN && expectedNaN;
        result.close = result.matchedNaN;
        result.nonFiniteMismatch = !result.close;
        result.difference = result.close ? 0.0 : std::numeric_limits<double>::infinity();
        result.relativeDifference = result.difference;
        return result;
    }

    const bool exactlyEqual =
        (realDifference ? *realDifference == 0.0 : observed.real == expected.real) &&
        observed.imaginary == expected.imaginary;
    if (exactlyEqual) {
        result.close = true;
        result.matchedInfinity = std::isinf(observed.real) || std::isinf(observed.imaginary);
        return result;
    }

    const bool nonFinite = std::isinf(observed.real) || std::isinf(observed.imaginary) ||
                           std::isinf(expected.real) || std::isinf(expected.imaginary);
    if (nonFinite) {
        result.nonFiniteMismatch = true;
        result.difference = std::numeric_limits<double>::infinity();
        result.relativeDifference = result.difference;
        return result;
    }

    result.difference = std::hypot(realDifference.value_or(observed.real - expected.real),
                                   observed.imaginary - expected.imaginary);
    if (!options.allClose && !options.computeElementwiseStatistics &&
        !options.reportMatchingElements)
        return result;
    const double expectedMagnitude = std::hypot(expected.real, expected.imaginary);
    result.relativeDifference =
        expectedMagnitude == 0.0
            ? (result.difference == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
            : result.difference / expectedMagnitude;
    if (options.arithmeticPrecision == ComparisonArithmeticPrecision::Float32) {
        const float observedReal = static_cast<float>(observed.real);
        const float observedImaginary = static_cast<float>(observed.imaginary);
        const float expectedReal = static_cast<float>(expected.real);
        const float expectedImaginary = static_cast<float>(expected.imaginary);
        const float observedMagnitude =
            options.elementwiseToleranceModel == ElementwiseToleranceModel::SymmetricUnitScaled
                ? std::hypot(observedReal, observedImaginary)
                : 0.0f;
        const float comparedDifference = std::hypot(
            realDifference ? static_cast<float>(*realDifference) : observedReal - expectedReal,
            observedImaginary - expectedImaginary);
        const float tolerance = elementwiseTolerance(
            observedMagnitude, std::hypot(expectedReal, expectedImaginary), options);
        result.tolerance = tolerance;
        result.close = (!realDifference || tolerance != 0.0f) &&
                       (options.strictElementwiseTolerance ? comparedDifference < tolerance
                                                           : comparedDifference <= tolerance);
    } else {
        const double observedMagnitude =
            options.elementwiseToleranceModel == ElementwiseToleranceModel::SymmetricUnitScaled
                ? std::hypot(observed.real, observed.imaginary)
                : 0.0;
        result.tolerance = elementwiseTolerance(observedMagnitude, expectedMagnitude, options);
        result.close = options.strictElementwiseTolerance ? result.difference < result.tolerance
                                                          : result.difference <= result.tolerance;
    }
    return result;
}

bool elementwiseStatisticsOnlyComparison(const ComparisonOptions& options) {
    return options.computeElementwiseStatistics && !options.computeFrobenius &&
           !options.computeUlp && !options.relativeFrobeniusTolerance &&
           !options.maximumUlpTolerance;
}

}  // namespace roc::hostnumerics::detail
