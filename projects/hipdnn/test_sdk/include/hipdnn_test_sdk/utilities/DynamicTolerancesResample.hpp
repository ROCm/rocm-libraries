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

namespace hipdnn_test_sdk::utilities::resample
{

using hipdnn_test_sdk::utilities::AbsRelTolerance;
using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::OpToleranceCoefficients;
using ResampleToleranceCoefficients = hipdnn_test_sdk::utilities::OpToleranceCoefficients;

/**
 * @brief Resample (pooling) operation categories modeled by the resample output tolerances.
 */
enum class ResampleToleranceMode : uint8_t
{
    MAXPOOL,
    AVGPOOL_EXCLUDE_PADDING,
    AVGPOOL_INCLUDE_PADDING
};

/**
 * @brief Per-element tolerance for a resample forward output stored as half, bfloat16, or float.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param mode Resample pooling mode.
 * @param windowSize Total elements in the pooling window (must be > 0).
 * @param wMin Minimum valid element count in a window (must satisfy 0 < wMin <= windowSize).
 * @param rmsIn Root mean square of the input tensor (finite and >= 0).
 * @param sameInputOutputType True if input and output share the same data type.
 * @param computeInDouble True if accumulation uses double precision (u = 2^-53), false for float
 *                        (u = 2^-24).
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if windowSize == 0, wMin == 0, wMin > windowSize, rmsIn is negative
 *         or non-finite, mode is unsupported, or coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateResampleFwdOutputTolerance(ResampleToleranceMode mode,
                                                    uint64_t windowSize,
                                                    uint64_t wMin,
                                                    double rmsIn,
                                                    bool sameInputOutputType,
                                                    bool computeInDouble = false,
                                                    const ResampleToleranceCoefficients& coeffs
                                                    = {})
{
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateModeledOutputType<OutputType>();
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateOpToleranceCoefficients(
        coeffs, "calculateResampleFwdOutputTolerance");

    if(windowSize == 0 || wMin == 0 || wMin > windowSize || !std::isfinite(rmsIn) || rmsIn < 0.0)
    {
        throw std::invalid_argument(
            "calculateResampleFwdOutputTolerance: windowSize and wMin must be positive with "
            "wMin <= windowSize, and rmsIn must be finite and not negative.");
    }

    const double uC = computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double c = coeffs.summationOrder.value_or(
        hipdnn_test_sdk::utilities::dynamic_tolerance_detail::defaultSummationOrder<OutputType>());
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double lam = hipdnn_test_sdk::utilities::dynamic_tolerance_detail::resolveOpLambda(
        0.0, static_cast<double>(windowSize), coeffs);
    const double lamTerm = (lam == 0.0) ? 0.0 : lam * eps;

    AbsRelTolerance tol;
    switch(mode)
    {
    case ResampleToleranceMode::MAXPOOL:
        return sameInputOutputType ? AbsRelTolerance{0.0, 0.0}
                                   : AbsRelTolerance{minNormal, 2.0 * eps};
    case ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING:
    case ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING:
    {
        const double sAvg = rmsIn / std::sqrt(static_cast<double>(wMin));
        const double sk = std::sqrt(static_cast<double>(windowSize)) * uC;
        tol.rtol = 2.0 * eps + c * sk + 2.0 * uC;
        tol.atol = (c * sk + lamTerm) * sAvg + minNormal;
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateResampleFwdOutputTolerance: unsupported ResampleToleranceMode.");
    }

    if(std::isnan(tol.atol) || !std::isfinite(tol.rtol))
    {
        throw std::overflow_error(
            "calculateResampleFwdOutputTolerance: the computed tolerance overflowed or is not a "
            "number.");
    }

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(tol.atol);
    return tol;
}

/**
 * @brief Per-element tolerance for a resample backward output stored as half, bfloat16, or float.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param mode Resample pooling mode.
 * @param windowSize Total elements in the pooling window (must be > 0).
 * @param overlap Maximum number of output windows contributing to one input element (must be > 0).
 * @param wMin Minimum valid element count in a window (must satisfy 0 < wMin <= windowSize).
 * @param rmsDy Root mean square of the dy gradient tensor (finite and >= 0).
 * @param sameInputOutputType True if input and output share the same data type.
 * @param computeInDouble True if accumulation uses double precision (u = 2^-53), false for float
 *                        (u = 2^-24).
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if windowSize == 0, overlap == 0, wMin == 0, wMin > windowSize,
 *         rmsDy is negative or non-finite, mode is unsupported, or coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateResampleBwdOutputTolerance(ResampleToleranceMode mode,
                                                    uint64_t windowSize,
                                                    uint64_t overlap,
                                                    uint64_t wMin,
                                                    double rmsDy,
                                                    bool sameInputOutputType,
                                                    bool computeInDouble = false,
                                                    const ResampleToleranceCoefficients& coeffs
                                                    = {})
{
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateModeledOutputType<OutputType>();
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateOpToleranceCoefficients(
        coeffs, "calculateResampleBwdOutputTolerance");

    if(windowSize == 0 || overlap == 0 || wMin == 0 || wMin > windowSize || !std::isfinite(rmsDy)
       || rmsDy < 0.0)
    {
        throw std::invalid_argument(
            "calculateResampleBwdOutputTolerance: windowSize, overlap, and wMin must be positive "
            "with wMin <= windowSize, and rmsDy must be finite and not negative.");
    }

    const double uC = computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double c = coeffs.summationOrder.value_or(
        hipdnn_test_sdk::utilities::dynamic_tolerance_detail::defaultSummationOrder<OutputType>());
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double lam = hipdnn_test_sdk::utilities::dynamic_tolerance_detail::resolveOpLambda(
        0.0, static_cast<double>(overlap), coeffs);
    const double lamTerm = (lam == 0.0) ? 0.0 : lam * eps;

    AbsRelTolerance tol;
    switch(mode)
    {
    case ResampleToleranceMode::MAXPOOL:
    {
        if(overlap == 1)
        {
            return sameInputOutputType ? AbsRelTolerance{0.0, 0.0}
                                       : AbsRelTolerance{minNormal, 2.0 * eps};
        }
        const double sqrtO = std::sqrt(static_cast<double>(overlap));
        const double s0 = sqrtO * rmsDy;
        const double sk = sqrtO * uC;
        tol.rtol = 2.0 * eps + (std::is_same_v<OutputType, float> ? c * sk : 0.0);
        tol.atol = (c * sk + lamTerm) * s0 + minNormal;
        break;
    }
    case ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING:
    case ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING:
    {
        const double sqrtO = std::sqrt(static_cast<double>(overlap));
        const double sBwd = sqrtO * rmsDy / static_cast<double>(wMin);
        const double sk = sqrtO * uC;
        tol.rtol = 2.0 * eps + c * sk + 2.0 * uC;
        tol.atol = (c * sk + lamTerm) * sBwd + minNormal;
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateResampleBwdOutputTolerance: unsupported ResampleToleranceMode.");
    }

    if(std::isnan(tol.atol) || !std::isfinite(tol.rtol))
    {
        throw std::overflow_error(
            "calculateResampleBwdOutputTolerance: the computed tolerance overflowed or is not a "
            "number.");
    }

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(tol.atol);
    return tol;
}

} // namespace hipdnn_test_sdk::utilities::resample
