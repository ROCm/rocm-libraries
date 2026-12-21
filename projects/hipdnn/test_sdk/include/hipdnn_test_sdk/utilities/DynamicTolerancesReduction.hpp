// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

namespace hipdnn_test_sdk::utilities::reduction
{

using hipdnn_test_sdk::utilities::AbsRelTolerance;
using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::OpToleranceCoefficients;
using ReductionToleranceCoefficients = hipdnn_test_sdk::utilities::OpToleranceCoefficients;

/**
 * @brief Reduction operation categories modeled by calculateReductionOutputTolerance().
 */
enum class ReductionToleranceMode : uint8_t
{
    ADD, ///< Sum reduction
    AVG, ///< Arithmetic mean reduction
    AMAX, ///< Maximum absolute value reduction
    NORM1, ///< L1 norm (sum of absolute values) reduction
    NORM2, ///< L2 norm (square root of sum of squares) reduction
    MUL, ///< Product reduction over all elements (including zeros)
    MUL_NO_ZEROS, ///< Product reduction excluding zero-valued elements
    MIN_OP, ///< Minimum value reduction
    MAX_OP ///< Maximum value reduction
};

/**
 * @brief Per-element tolerance for a reduction output stored as half, bfloat16, or float.
 *
 * Selection modes (MIN_OP, MAX_OP, AMAX) are exact when input and output share the same type and
 * suffer only output rounding when cast. Arithmetic modes bound summation-order, optional mean
 * division/sqrt/product rounding, engine lambda allowance, and flushed denormals.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param mode Reduction mode.
 * @param k Number of reduced elements (must be > 0).
 * @param rmsX Root mean square of the input tensor (finite and >= 0).
 * @param sameInputOutputType True if input and output share the same data type.
 * @param computeInDouble True if accumulation uses double precision (u = 2^-53), false for float
 *                        (u = 2^-24).
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if k == 0, rmsX is negative or non-finite, mode is unsupported, or
 *         coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateReductionOutputTolerance(ReductionToleranceMode mode,
                                                  uint64_t k,
                                                  double rmsX,
                                                  bool sameInputOutputType,
                                                  bool computeInDouble = false,
                                                  const ReductionToleranceCoefficients& coeffs = {})
{
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateModeledOutputType<OutputType>();
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateOpToleranceCoefficients(
        coeffs, "calculateReductionOutputTolerance");

    if(k == 0 || !hipdnn_test_sdk::utilities::dynamic_tolerance_detail::isFiniteNonNegative(rmsX))
    {
        throw std::invalid_argument(
            "calculateReductionOutputTolerance: k must be positive and rmsX must be finite and "
            "not negative.");
    }

    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double uC = computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double c = coeffs.summationOrder.value_or(
        hipdnn_test_sdk::utilities::dynamic_tolerance_detail::defaultSummationOrder<OutputType>());
    const auto kDouble = static_cast<double>(k);
    const double sqrtK = std::sqrt(kDouble);
    const double sk = sqrtK * uC;
    const double lam = hipdnn_test_sdk::utilities::dynamic_tolerance_detail::resolveOpLambda(
        0.0, kDouble, coeffs);
    const double lamTerm = (lam == 0.0) ? 0.0 : lam * eps;

    AbsRelTolerance tol;
    switch(mode)
    {
    case ReductionToleranceMode::MIN_OP:
    case ReductionToleranceMode::MAX_OP:
    case ReductionToleranceMode::AMAX:
        return sameInputOutputType ? AbsRelTolerance{0.0, 0.0}
                                   : AbsRelTolerance{minNormal, 2.0 * eps};
    case ReductionToleranceMode::ADD:
    {
        const double s0 = sqrtK * rmsX;
        tol.rtol = 2.0 * eps + c * sk;
        tol.atol = (c * sk + lamTerm) * s0 + minNormal;
        break;
    }
    case ReductionToleranceMode::AVG:
    {
        const double sAvg = rmsX / sqrtK;
        tol.rtol = 2.0 * eps + c * sk + 2.0 * uC;
        tol.atol = (c * sk + lamTerm) * sAvg + minNormal;
        break;
    }
    case ReductionToleranceMode::NORM1:
    {
        const double sN1 = kDouble * rmsX;
        tol.rtol = 2.0 * eps + c * sk;
        tol.atol = (c * sk + lamTerm) * sN1 + minNormal;
        break;
    }
    case ReductionToleranceMode::NORM2:
    {
        const double sN2 = sqrtK * rmsX;
        tol.rtol = 2.0 * eps + 0.5 * c * sk + 2.0 * uC;
        tol.atol = (0.5 * c * sk + lamTerm) * sN2 + minNormal;
        break;
    }
    case ReductionToleranceMode::MUL:
    case ReductionToleranceMode::MUL_NO_ZEROS:
    {
        const double kTerm = c * kDouble * uC;
        tol.rtol = 2.0 * eps + kTerm;
        tol.atol = (kTerm + lamTerm) * std::max(rmsX, 1.0) + minNormal;
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateReductionOutputTolerance: unsupported ReductionToleranceMode.");
    }

    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateAbsRelTolerance<OutputType>(
        tol, "calculateReductionOutputTolerance");
    return tol;
}

} // namespace hipdnn_test_sdk::utilities::reduction
