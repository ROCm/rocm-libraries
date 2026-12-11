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
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

namespace hipdnn_test_sdk::utilities::rmsnorm
{
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;

/**
 * @brief Calculates the expected tolerance for RMSNorm forward operations.
 *
 * RMSNorm: y[n,c,h,w] = x[n,c,h,w] / RMS(x) * scale[c] [+ bias[c]]
 * where RMS is computed across channels for each (batch, spatial) position.
 *
 * Error sources:
 * 1. Sum of squares accumulation: C multiply-adds (dominant)
 * 2. Nonlinear operations: div, sqrt, reciprocal (O(u) each)
 * 3. Output multiply by scale and optional bias add
 *
 * Uses the shared computeGamma() helper for the accumulation error growth factor,
 * then propagates that error through the nonlinear chain (div, sqrt, reciprocal).
 *
 * @tparam OutputType  Data type of y output tensor
 * @tparam InputType   Data type of x input tensor
 * @tparam ComputeType Data type for intermediate computation (default: float)
 * @param xMin       Minimum value in input tensor x
 * @param xMax       Maximum value in input tensor x
 * @param scaleMin   Minimum value in scale tensor
 * @param scaleMax   Maximum value in scale tensor
 * @param nChannels  Number of channels C (the reduction dimension)
 * @param biasMin    Minimum value in bias tensor (0 if no bias)
 * @param biasMax    Maximum value in bias tensor (0 if no bias)
 * @return Calculated tolerance value as float
 *
 * Known Limitations:
 * - Black-box: does not use kernel implementation details
 * - Conservative bound from nonlinear propagation (may overestimate for sparse
 *   activations where most channels are near zero but max(|x|) is large)
 * - Assumes RMS ~ max(|x|); sparse-spike workloads get looser tolerances
 * - NONLINEAR_OPS_UPPER_BOUND=5 models worst-case op count; hardware rsqrt fusion
 *   or multiply reordering may produce fewer rounding errors in practice
 * - No backward pass support (only forward)
 * - No invRms-specific tolerance (training mode)
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateRMSNormFwdTolerance(double xMin,
                                   double xMax,
                                   double scaleMin,
                                   double scaleMax,
                                   int64_t nChannels,
                                   double biasMin = 0.0,
                                   double biasMax = 0.0)
{
    validateComputeType<ComputeType>();

    if(nChannels < 1)
    {
        throw std::invalid_argument("nChannels must be at least 1.");
    }

    // Compute bounds
    const double maxAbsX = std::max(std::abs(xMin), std::abs(xMax));
    const double maxAbsScale = std::max(std::abs(scaleMin), std::abs(scaleMax));
    const double maxAbsBias = std::max(std::abs(biasMin), std::abs(biasMax));

    // Sum of squares accumulation error
    // S = sum_{c=0}^{C-1} x_c^2 (self-product)
    const auto numberOfAccumulations = static_cast<uint64_t>(nChannels);
    const double maxProduct = maxAbsX * maxAbsX; // self-product
    const double sumAbsProductBound = static_cast<double>(numberOfAccumulations) * maxProduct;

    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());

    // Use shared computeGamma() for the error growth factor
    const double gamma = computeGamma(numberOfAccumulations, epsilon);
    validateGamma(gamma);

    double accumulatedTolerance = gamma * sumAbsProductBound;

    // Input casting error (if InputType precision > ComputeType precision).
    // Unlike conv (which casts two distinct tensors, factor 2), RMSNorm squares a single
    // tensor, so only one operand is cast per product term -- factor 1.
    // This error is added to accumulatedTolerance before nonlinear propagation, so it is
    // propagated through the same div/sqrt/recip chain as the accumulation error.
    accumulatedTolerance += computeInputCastingError<InputType, ComputeType>(sumAbsProductBound, 1);

    // Propagate accumulation error through the nonlinear chain to get output error.
    //
    // Derivation of the accTol / (2 * sumAbsProductBound) term:
    //   invRms = (S/C + eps)^(-1/2),  so  d(invRms)/dS = -1/(2C) * (S/C+eps)^(-3/2)
    //   |delta_invRms| = |d(invRms)/dS| * |delta_S| = accTol / (2C * RMS^3)
    //   |delta_invRms / invRms| = accTol / (2 * S)    [since invRms = 1/RMS, eps << S/C]
    //                           = accTol / (2 * C * mean(x^2))
    //   Using the worst-case bound S = sumAbsProductBound = C * maxAbsX^2:
    //     |delta_invRms / invRms| <= accTol / (2 * C * maxAbsX^2) = gamma / 2
    //   Absolute output error: y = x * invRms * scale, so
    //     |delta_y| = |x * invRms * scale| * |delta_invRms / invRms|
    //   Under the worst-case bound invRms = 1/RMS approx 1/maxAbsX:
    //     |x * invRms| <= maxAbsX * (1/maxAbsX) = 1
    //     |delta_y| <= maxAbsScale * accTol / (2 * sumAbsProductBound)
    //               =  maxAbsScale * gamma / 2
    //
    // Additional per-op rounding (div, sqrt, recip, 2 muls) and bias:
    //   Since |y| <= maxAbsScale (under the same invRms approx 1/maxAbsX assumption):
    //   |delta_y| += NONLINEAR_OPS_UPPER_BOUND * u * maxAbsScale
    //             += maxAbsBias * epsilon
    //
    // Upper bound on distinct rounding ops: div(S,C) + sqrt + recip + mul(x,invRms) + mul(*,scale).
    // Hardware may fuse some (e.g. rsqrt), so 5 is a modelling upper bound, not a literal count.
    constexpr double NONLINEAR_OPS_UPPER_BOUND = 5.0;

    double propagatedTolerance = 0.0;

    // When maxAbsX == 0, all inputs are zero. S = 0, invRms = 1/sqrt(eps),
    // y = 0*invRms*scale + bias = bias.
    // Accumulation error is zero, the nonlinear-ops term on the x*invRms*scale chain vanishes,
    // and maxOutputMagnitude reduces to maxAbsBias, leaving only the bias-related terms.
    if(maxAbsX > 0.0)
    {
        propagatedTolerance = (accumulatedTolerance / (2.0 * sumAbsProductBound)) * maxAbsScale;
        propagatedTolerance += NONLINEAR_OPS_UPPER_BOUND * epsilon * maxAbsScale;
    }
    propagatedTolerance += maxAbsBias * epsilon;

    // Output casting error (if OutputType precision < ComputeType precision).
    // Output magnitude bound: under invRms approx 1/maxAbsX, |y| <= maxAbsScale + maxAbsBias.
    // When maxAbsX == 0, the x*invRms*scale term is zero, so |y| <= maxAbsBias.
    const double maxOutputMagnitude = (maxAbsX > 0.0 ? maxAbsScale : 0.0) + maxAbsBias;
    propagatedTolerance += computeOutputCastingError<OutputType, ComputeType>(maxOutputMagnitude);

    validateToleranceRange<OutputType>(propagatedTolerance);

    return static_cast<float>(propagatedTolerance);
}

using hipdnn_test_sdk::utilities::AbsRelTolerance;
using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::OpToleranceCoefficients;
using hipdnn_test_sdk::utilities::RoundingPoint;
using RMSNormToleranceCoefficients = hipdnn_test_sdk::utilities::OpToleranceCoefficients;

/**
 * @brief Output tensor categories modeled for RMS normalization dynamic tolerances.
 */
enum class RMSNormOutputKind : uint8_t
{
    Y, ///< Normalized and affine-transformed forward output tensor
    INV_RMS, ///< Saved per-instance inverse root mean square 1 / sqrt(mean(x^2) + eps)
    DX, ///< Backward input gradient tensor
    DSCALE, ///< Backward scale parameter gradient
    DBIAS ///< Backward bias parameter gradient
};

/**
 * @brief Physical parameters driving RMS normalization forward per-element output tolerance.
 */
struct RMSNormFwdToleranceParams
{
    /// Forward output tensor category to model.
    RMSNormOutputKind kind = RMSNormOutputKind::Y;
    /// Number of elements in the normalized channel dimension C (element count; >= 1).
    uint64_t normalizedSize = 1;
    /// Root mean square of input tensor x (input units; finite and >= 0).
    double rmsX = 0.0;
    /// Root mean square of scale tensor (scale units; finite and >= 0).
    double rmsScale = 1.0;
    /// Root mean square of bias tensor (output units; finite and >= 0).
    double rmsBias = 0.0;
    /// RMS normalization variance stabilization constant (squared input units; finite and > 0).
    double epsilonRms = 1e-5;
    /// Product of fused post-normalization multiplicative scales (dimensionless; finite and >= 0).
    double outputScale = 1.0;
    /// True if intermediate computation uses double (u = 2^-53), false for float (u = 2^-24).
    bool computeInDouble = false;
    /// Intermediate narrow-type rounding points along fused pointwise epilogues.
    std::vector<RoundingPoint> roundingPoints;
};

/**
 * @brief Physical parameters driving RMS normalization backward per-element output tolerance.
 */
struct RMSNormBwdToleranceParams
{
    /// Backward output tensor category to model.
    RMSNormOutputKind kind = RMSNormOutputKind::DX;
    /// Number of elements in the normalized channel dimension C (element count; >= 1).
    uint64_t normalizedSize = 1;
    /// Number of outer elements reduced for DSCALE/DBIAS (total_elems / C; element count; >= 1).
    uint64_t outerSize = 1;
    /// Root mean square of output gradient dy (gradient units; finite and >= 0).
    double rmsDy = 0.0;
    /// Root mean square of scale tensor (scale units; finite and >= 0).
    double rmsScale = 1.0;
    /// Root mean square of saved inverse RMS (inverse input units; finite and >= 0).
    double rmsInvRms = 1.0;
    /// Root mean square of normalized activation x * invRms (dimensionless; finite and >= 0).
    double rmsXhat = 1.0;
    /// True if intermediate computation uses double (u = 2^-53), false for float (u = 2^-24).
    bool computeInDouble = false;
    /// Intermediate narrow-type rounding points along fused pointwise prologues/epilogues.
    std::vector<RoundingPoint> roundingPoints;
};

/**
 * @brief Per-element tolerance for an RMS normalization forward output (Y, INV_RMS) stored as
 * half, bfloat16, or float.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param params Physical parameters describing the forward output and input moments.
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if normalizedSize == 0, epsilonRms <= 0 or non-finite,
 *         moments/rounding points are negative/non-finite, kind is unsupported for forward, or
 *         coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateRMSNormFwdOutputTolerance(const RMSNormFwdToleranceParams& params,
                                                   const RMSNormToleranceCoefficients& coeffs = {})
{
    namespace detail_tol = hipdnn_test_sdk::utilities::dynamic_tolerance_detail;
    detail_tol::validateModeledOutputType<OutputType>();
    detail_tol::validateOpToleranceCoefficients(coeffs, "calculateRMSNormFwdOutputTolerance");

    if(params.normalizedSize == 0 || !std::isfinite(params.epsilonRms) || params.epsilonRms <= 0.0
       || !detail_tol::isFiniteNonNegative(params.rmsX)
       || !detail_tol::isFiniteNonNegative(params.rmsScale)
       || !detail_tol::isFiniteNonNegative(params.rmsBias)
       || !detail_tol::isFiniteNonNegative(params.outputScale))
    {
        throw std::invalid_argument(
            "calculateRMSNormFwdOutputTolerance: normalizedSize must be >= 1, epsilonRms must be "
            "finite and > 0, and moments and outputScale must be finite and not negative.");
    }

    const double roundingPointError = detail_tol::validateAndSumRoundingPoints(
        params.roundingPoints, "calculateRMSNormFwdOutputTolerance");

    const double uC = params.computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double cAccum = coeffs.summationOrder.value_or(DEFAULT_FLOAT_SUMMATION_ORDER);
    const auto cDouble = static_cast<double>(params.normalizedSize);
    const double sk = std::sqrt(cDouble) * uC;
    const double lam = detail_tol::resolveOpLambda(0.0, cDouble, coeffs);
    const double lamEps = (lam == 0.0) ? 0.0 : lam * eps;

    AbsRelTolerance tol;
    switch(params.kind)
    {
    case RMSNormOutputKind::INV_RMS:
    {
        const double invRmsTyp = 1.0 / std::sqrt(params.rmsX * params.rmsX + params.epsilonRms);
        tol.rtol = 2.0 * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += cAccum * sk + 4.0 * uC;
        }
        tol.atol = (cAccum * sk + 4.0 * uC + lamEps) * invRmsTyp + minNormal;
        break;
    }
    case RMSNormOutputKind::Y:
    {
        const double sigY = (params.rmsScale + params.rmsBias) * params.outputScale;
        tol.rtol = 2.0 * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += cAccum * sk + 6.0 * uC;
        }
        tol.atol = (cAccum * sk + 6.0 * uC) * params.rmsScale * params.outputScale
                   + uC * params.rmsBias * params.outputScale + lamEps * sigY + roundingPointError
                   + minNormal;
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateRMSNormFwdOutputTolerance: unsupported RMSNormOutputKind.");
    }

    detail_tol::validateAbsRelTolerance<OutputType>(tol, "calculateRMSNormFwdOutputTolerance");
    return tol;
}

/**
 * @brief Per-element tolerance for an RMS normalization backward output (DX, DSCALE, DBIAS) stored
 * as half, bfloat16, or float.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param params Physical parameters describing the backward output and input moments.
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if normalizedSize == 0 or outerSize == 0, moments/rounding points
 *         are negative/non-finite, kind is unsupported for backward, or coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateRMSNormBwdOutputTolerance(const RMSNormBwdToleranceParams& params,
                                                   const RMSNormToleranceCoefficients& coeffs = {})
{
    namespace detail_tol = hipdnn_test_sdk::utilities::dynamic_tolerance_detail;
    detail_tol::validateModeledOutputType<OutputType>();
    detail_tol::validateOpToleranceCoefficients(coeffs, "calculateRMSNormBwdOutputTolerance");

    if(params.normalizedSize == 0 || params.outerSize == 0
       || !detail_tol::isFiniteNonNegative(params.rmsDy)
       || !detail_tol::isFiniteNonNegative(params.rmsScale)
       || !detail_tol::isFiniteNonNegative(params.rmsInvRms)
       || !detail_tol::isFiniteNonNegative(params.rmsXhat))
    {
        throw std::invalid_argument(
            "calculateRMSNormBwdOutputTolerance: normalizedSize and outerSize must be >= 1 and "
            "moments must be finite and not negative.");
    }

    const double roundingPointError = detail_tol::validateAndSumRoundingPoints(
        params.roundingPoints, "calculateRMSNormBwdOutputTolerance");

    const double uC = params.computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double cAccum = coeffs.summationOrder.value_or(DEFAULT_FLOAT_SUMMATION_ORDER);
    const auto cDouble = static_cast<double>(params.normalizedSize);
    const auto oDouble = static_cast<double>(params.outerSize);

    AbsRelTolerance tol;
    switch(params.kind)
    {
    case RMSNormOutputKind::DBIAS:
    {
        const double sqrtO = std::sqrt(oDouble);
        const double sk = sqrtO * uC;
        const double lam = detail_tol::resolveOpLambda(0.0, oDouble, coeffs);
        const double lamEps = (lam == 0.0) ? 0.0 : lam * eps;
        const double s0 = sqrtO * params.rmsDy;
        tol.rtol = 2.0 * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += cAccum * sk;
        }
        tol.atol = (cAccum * sk + lamEps) * s0 + roundingPointError + minNormal;
        break;
    }
    case RMSNormOutputKind::DSCALE:
    {
        const double sqrtO = std::sqrt(oDouble);
        const double sk = sqrtO * uC;
        const double lam = detail_tol::resolveOpLambda(0.0, oDouble, coeffs);
        const double lamEps = (lam == 0.0) ? 0.0 : lam * eps;
        const double s0 = sqrtO * params.rmsXhat * params.rmsDy;
        tol.rtol = 2.0 * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += cAccum * sk;
        }
        tol.atol = (cAccum * sk + lamEps) * s0 + roundingPointError + minNormal;
        break;
    }
    case RMSNormOutputKind::DX:
    {
        const double sk = std::sqrt(cDouble) * uC;
        const double lam = detail_tol::resolveOpLambda(0.0, cDouble, coeffs);
        const double lamEps = (lam == 0.0) ? 0.0 : lam * eps;
        const double sigDx
            = params.rmsScale * params.rmsInvRms * params.rmsDy * (1.0 + params.rmsXhat);
        tol.rtol = 2.0 * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += cAccum * sk + 6.0 * uC;
        }
        tol.atol = (cAccum * sk + 6.0 * uC + lamEps) * sigDx + roundingPointError + minNormal;
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateRMSNormBwdOutputTolerance: unsupported RMSNormOutputKind.");
    }

    detail_tol::validateAbsRelTolerance<OutputType>(tol, "calculateRMSNormBwdOutputTolerance");
    return tol;
}

} // namespace hipdnn_test_sdk::utilities::rmsnorm
