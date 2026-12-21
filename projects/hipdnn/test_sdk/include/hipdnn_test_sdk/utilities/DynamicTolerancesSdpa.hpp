// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

namespace hipdnn_test_sdk::utilities::sdpa
{
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;

/**
 * @brief Calculates the expected tolerance for SDPA forward operations.
 *
 * SDPA: O = softmax(Q @ K^T * scale) @ V
 *
 * Three error accumulation stages:
 *
 * Stage 1 (Q @ K^T): D (head_dim) multiply-accumulate operations per score.
 *   Standard dot-product error bounded by computeGamma(D) * sumAbsProductBound.
 *   The score error is propagated through softmax (L1-Lipschitz-1, upper bound)
 *   and then weighted by V in the P@V stage.
 *
 * Stage 2 (Softmax): Skv accumulations of exp() values plus division.
 *   Bounded using Blanchard et al.: sum |delta_P| <= gamma(Skv) + (Skv+1)*u
 *   since sum(P) = 1.  Softmax is self-bounding (probabilities in [0, 1]).
 *
 * Stage 3 (P @ V): Skv multiply-accumulate operations per output element.
 *   Tight bound from convex combination: sum |P[skv] * V[skv,dv]| <= max(|V|)
 *   since P is a probability distribution.
 *
 * Input casting errors are computed per-stage:
 *   - Q/K cast affects Stage 1 (2 distinct inputs)
 *   - V cast affects Stage 3 (1 distinct input)
 *
 * @tparam OutputType  Data type of O output tensor
 * @tparam InputType   Data type of Q, K, V input tensors
 * @tparam ComputeType Data type for intermediate computation (default: float)
 * @param qMin     Minimum value in Q tensor
 * @param qMax     Maximum value in Q tensor
 * @param kMin     Minimum value in K tensor
 * @param kMax     Maximum value in K tensor
 * @param vMin     Minimum value in V tensor
 * @param vMax     Maximum value in V tensor
 * @param headDim  D - the head dimension (Q@K^T dot product length)
 * @param seqKv    Skv - key/value sequence length (softmax + P@V accumulation length)
 * @param scale    Attention scale factor (nullopt = 1.0, no scaling)
 * @return Calculated tolerance value as float
 *
 * Known Limitations:
 * - Black-box: does not use kernel implementation details
 * - Uses max-norm bounds; actual data distribution may allow tighter tolerances
 * - Softmax L1-Lipschitz-1 bound is an upper bound (contraction, not equality)
 * - Does not account for causal mask reducing effective sequence length
 * - Does not account for dropout (when supported)
 * - No backward pass tolerance (SdpaBwd)
 *
 * Future Improvements:
 * - ITensor& approach for tighter bounds using actual Q/K/V norms
 * - Per-position tolerance (accounts for causal mask effective Skv)
 * - SDPA backward pass tolerance (when SdpaBwd is added)
 * - Dropout error contribution (when dropout is supported in CPU ref)
 * - FP8 support (descale/scale tensor integration)
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateSdpaFwdTolerance(double qMin,
                                double qMax,
                                double kMin,
                                double kMax,
                                double vMin,
                                double vMax,
                                int64_t headDim,
                                int64_t seqKv,
                                std::optional<double> scale = std::nullopt)
{
    validateComputeType<ComputeType>();

    if(headDim < 1)
    {
        throw std::invalid_argument("headDim must be at least 1.");
    }
    if(seqKv < 1)
    {
        throw std::invalid_argument("seqKv must be at least 1.");
    }

    // Compute bounds
    const double maxAbsQ = std::max(std::abs(qMin), std::abs(qMax));
    const double maxAbsK = std::max(std::abs(kMin), std::abs(kMax));
    const double maxAbsV = std::max(std::abs(vMin), std::abs(vMax));

    // An absent scale is 1.0 (no scaling), as in cuDNN.
    const double absScale = std::abs(scale.value_or(1.0F));

    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());

    // =========================================================================
    // Stage 1: Q @ K^T dot product error
    // =========================================================================
    // dot = sum_{d=0}^{D-1} Q[d] * K[d]
    // S = dot * scale
    const auto d = static_cast<uint64_t>(headDim);
    const double maxProductQk = maxAbsQ * maxAbsK;
    const double sumAbsProductBoundQk = static_cast<double>(d) * maxProductQk;

    const double gammaD = computeGamma(d, epsilon);
    validateGamma(gammaD);

    // Absolute error in score S:
    //   dot product error * |scale| + scale-multiply rounding
    const double scoreError
        = gammaD * sumAbsProductBoundQk * absScale + sumAbsProductBoundQk * absScale * epsilon;

    // =========================================================================
    // Stage 2: Softmax error (Blanchard et al.)
    // =========================================================================
    // Softmax is self-bounding: probabilities in [0, 1], sum = 1.
    // Score error propagates through softmax with L1 Lipschitz constant <= 1
    // (upper bound via Jacobian J_ij = P_i(delta_ij - P_j); not tight).
    //
    // Internal softmax absolute error bound (Blanchard et al.):
    //   |delta_P[skv]| <= P[skv] * (gamma_Skv + (Skv + 1) * u)
    // Summing over all positions (using sum P = 1):
    //   sum |delta_P| <= gamma_Skv + (Skv + 1) * u
    const auto skv = static_cast<uint64_t>(seqKv);

    const double gammaSkv = computeGamma(skv, epsilon);
    validateGamma(gammaSkv);

    const double softmaxError = gammaSkv + (static_cast<double>(skv) + 1.0) * epsilon;

    // =========================================================================
    // Stage 3: P @ V weighted sum error
    // =========================================================================
    // O[dv] = sum_{skv} P[skv] * V[skv, dv]
    // P is a probability distribution (sums to 1), so this is a convex combination:
    //   sum |P[skv] * V[skv,dv]| <= max(|V|)  (tight bound)
    //
    // Reuses gammaSkv since P@V has Skv accumulations (same dimension).
    const double pvAccumError = gammaSkv * maxAbsV;

    // =========================================================================
    // Combined tolerance
    // =========================================================================
    // 1. Q@K^T error propagated through softmax (L1-Lipschitz-1) then P@V:
    //    scoreError * maxAbsV
    // 2. Softmax internal error propagated through P@V:
    //    softmaxError * maxAbsV
    // 3. P@V accumulation error (convex combination tight bound):
    //    pvAccumError
    double totalTolerance = scoreError * maxAbsV // Stage 1 propagated
                            + softmaxError * maxAbsV // Stage 2 propagated
                            + pvAccumError; // Stage 3

    // =========================================================================
    // Input casting error — per stage
    // =========================================================================
    // Stage 1 (Q@K^T): 2 distinct input tensors (Q, K).
    //   Signal bound = sumAbsProductBoundQk * absScale (score magnitude).
    //   Propagated through softmax + P@V → multiply by maxAbsV.
    const double castErrorQkt
        = computeInputCastingError<InputType, ComputeType>(sumAbsProductBoundQk * absScale, 2);
    totalTolerance += castErrorQkt * maxAbsV;

    // Stage 3 (P@V): 1 distinct input tensor (V).
    //   Signal bound = maxAbsV (tight, since P is a probability distribution).
    //   Already in output space.
    const double castErrorPv = computeInputCastingError<InputType, ComputeType>(maxAbsV, 1);
    totalTolerance += castErrorPv;

    // =========================================================================
    // Output casting error
    // =========================================================================
    // Output magnitude bound: O is a convex combination of V, so |O| <= max(|V|).
    const double maxOutputMagnitude = maxAbsV;
    totalTolerance += computeOutputCastingError<OutputType, ComputeType>(maxOutputMagnitude);

    // =========================================================================
    // Validate and return
    // =========================================================================
    validateToleranceRange<OutputType>(totalTolerance);

    return static_cast<float>(totalTolerance);
}

using hipdnn_test_sdk::utilities::AbsRelTolerance;
using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::OpToleranceCoefficients;

/**
 * @brief Output tensor categories modeled for SDPA forward output tolerances.
 */
enum class SdpaOutputKind : uint8_t
{
    O, ///< Attention output tensor softmax(Q * K^T * scale + bias) * V
    STATS, ///< Row-wise log-sum-exp (LSE) softmax normalization statistics
    MAX, ///< Row-wise maximum attention logit
    SUM_EXP ///< Row-wise sum of shifted exponentials
};

/**
 * @brief Output tensor categories modeled for SDPA backward output tolerances.
 */
enum class SdpaBwdOutputKind : uint8_t
{
    DQ, ///< Backward gradient with respect to query tensor Q
    DK, ///< Backward gradient with respect to key tensor K
    DV, ///< Backward gradient with respect to value tensor V
    DBIAS, ///< Backward gradient with respect to attention bias tensor
    DSINK ///< Backward gradient with respect to attention sink tensor
};

/**
 * @brief Physical parameters driving SDPA forward per-element output tolerance.
 */
struct SdpaFwdToleranceParams
{
    /// Forward output tensor category to model.
    SdpaOutputKind kind = SdpaOutputKind::O;
    /// Query/key head dimension D_qk (element count; >= 1).
    uint64_t headDimQk = 1;
    /// Effective attended key/value sequence length S_eff under causal/window masks (element count; finite and >= 1.0).
    double effectiveSeqKv = 1.0;
    /// Typical attention logit spread sigma_S before softmax (logit units; finite and >= 0).
    double logitSpread = 1.0;
    /// Effective root mean square of V scaled by descale_v, scale_o, and dropout (output units; finite and >= 0).
    double vEffectiveRms = 1.0;
    /// True if FP8 softmax probability quantization (scale_s/descale_s) is active.
    bool hasFp8SoftmaxQuantization = false;
    /// Optional finite non-negative max|ref| of the O output tensor for hybrid O(N) tightening.
    /// When set alongside `refLambda` in SdpaFwdToleranceCoefficients, tightens O's atol to
    /// min(atol_O1, max(floor_phys, refLambda * eps * refMaxAbs)) when an O(1) ceiling is
    /// configured, or max(floor_phys, refLambda * eps * refMaxAbs) otherwise. Ignored for
    /// STATS, MAX, and SUM_EXP outputs.
    std::optional<double> refMaxAbs;
};

/**
 * @brief Physical parameters driving SDPA backward per-element output tolerance.
 */
struct SdpaBwdToleranceParams
{
    /// Backward output gradient category to model.
    SdpaBwdOutputKind kind = SdpaBwdOutputKind::DQ;
    /// Query sequence length S_q (element count; >= 1).
    uint64_t seqQ = 1;
    /// Key/value sequence length S_kv (element count; >= 1).
    uint64_t seqKv = 1;
    /// Query/key head dimension D_qk (element count; >= 1).
    uint64_t headDimQk = 1;
    /// Value head dimension D_v (element count; >= 1).
    uint64_t headDimV = 1;
    /// Grouped-query attention ratio H_q / H_kv (head count ratio; >= 1).
    uint64_t gqaGroupSize = 1;
    /// Batch size B (sample count; >= 1).
    uint64_t batchSize = 1;
    /// Elements summed per dBias element across broadcast dimensions (element count; >= 1).
    uint64_t dBiasBroadcastFactor = 1;
    /// Attention scale factor magnitude (inverse logit units; finite and >= 0).
    double scale = 1.0;
    /// Effective root mean square of query tensor Q (input units; finite and >= 0).
    double rmsQ = 1.0;
    /// Effective root mean square of key tensor K (input units; finite and >= 0).
    double rmsK = 1.0;
    /// Effective root mean square of value tensor V (input units; finite and >= 0).
    double rmsV = 1.0;
    /// Effective root mean square of output gradient dO (gradient units; finite and >= 0).
    double rmsDo = 1.0;
    /// True if a causal or sliding-window attention mask is active.
    bool hasWindowOrCausal = false;
    /// Optional finite non-negative max|ref| of this output tensor for hybrid O(N) tightening.
    /// When set alongside a reference-output multiplier in SdpaBwdToleranceCoefficients,
    /// tightens atol to min(atol_O1, max(floor_phys, refLambda * eps * refMaxAbs)) when an O(1)
    /// ceiling is configured, or max(floor_phys, refLambda * eps * refMaxAbs) otherwise.
    std::optional<double> refMaxAbs;
};

/**
 * @brief Engine-set tolerance coefficients for SDPA forward outputs.
 *
 * Extends OpToleranceCoefficients with an optional reference-output `max|ref|` tightening
 * multiplier (`refLambda`) applied to attention output `O` only (STATS, MAX, and SUM_EXP
 * remain pure O(1) physics).
 */
struct SdpaFwdToleranceCoefficients : OpToleranceCoefficients
{
    SdpaFwdToleranceCoefficients() = default;

    // NOLINTNEXTLINE(google-explicit-constructor)
    SdpaFwdToleranceCoefficients(const OpToleranceCoefficients& base)
        : OpToleranceCoefficients(base)
    {
    }

    /// Optional reference-output `max|ref|` tightening multiplier for `SdpaOutputKind::O`.
    std::optional<double> refLambda;

    /// Returns true if a reference-output tightening multiplier applies to `kind`.
    [[nodiscard]] bool hasRefLambdaFor(SdpaOutputKind kind) const
    {
        return kind == SdpaOutputKind::O && refLambda.has_value();
    }
};

using SdpaToleranceCoefficients = OpToleranceCoefficients;

namespace sdpa_detail
{

inline double resolveHybridAtol(double floorPhys,
                                double sig,
                                double eps,
                                double lamO1,
                                bool hasO1Ceiling,
                                const std::optional<double>& refLam,
                                const std::optional<double>& refMaxAbs)
{
    const double lamEps = (lamO1 == 0.0) ? 0.0 : lamO1 * eps;
    const double atolO1 = floorPhys + lamEps * sig;
    if(refMaxAbs.has_value() && refLam.has_value())
    {
        const double atolRef = std::max(floorPhys, (*refLam) * eps * (*refMaxAbs));
        return hasO1Ceiling ? std::min(atolO1, atolRef) : atolRef;
    }
    return atolO1;
}

} // namespace sdpa_detail

/**
 * @brief Engine-set tolerance coefficients for SDPA backward outputs.
 *
 * Extends OpToleranceCoefficients with optional per-gradient O(1) ceiling multipliers
 * (overriding base `lambda` for that gradient) and optional reference-output `max|ref|`
 * tightening multipliers (`refLambda` fallback and per-gradient overrides).
 */
struct SdpaBwdToleranceCoefficients : OpToleranceCoefficients
{
    SdpaBwdToleranceCoefficients() = default;

    // NOLINTNEXTLINE(google-explicit-constructor)
    SdpaBwdToleranceCoefficients(const OpToleranceCoefficients& base)
        : OpToleranceCoefficients(base)
    {
    }

    /// Optional per-gradient O(1) ceiling multiplier overrides (override base `lambda`).
    std::optional<double> dqLambda;
    std::optional<double> dkLambda;
    std::optional<double> dvLambda;
    std::optional<double> dbiasLambda;
    std::optional<double> dsinkLambda;

    /// Optional shared fallback multiplier for hybrid `max|ref|` tightening.
    std::optional<double> refLambda;
    /// Optional per-gradient multiplier overrides for hybrid `max|ref|` tightening.
    std::optional<double> refDqLambda;
    std::optional<double> refDkLambda;
    std::optional<double> refDvLambda;
    std::optional<double> refDbiasLambda;
    std::optional<double> refDsinkLambda;

    /// Returns the resolved reference-output tightening multiplier for `kind`, if configured.
    [[nodiscard]] std::optional<double> refLambdaFor(SdpaBwdOutputKind kind) const
    {
        switch(kind)
        {
        case SdpaBwdOutputKind::DQ:
            return refDqLambda.has_value() ? refDqLambda : refLambda;
        case SdpaBwdOutputKind::DK:
            return refDkLambda.has_value() ? refDkLambda : refLambda;
        case SdpaBwdOutputKind::DV:
            return refDvLambda.has_value() ? refDvLambda : refLambda;
        case SdpaBwdOutputKind::DBIAS:
            return refDbiasLambda.has_value() ? refDbiasLambda : refLambda;
        case SdpaBwdOutputKind::DSINK:
            return refDsinkLambda.has_value() ? refDsinkLambda : refLambda;
        default:
            return std::nullopt;
        }
    }

    /// Returns true if a reference-output tightening multiplier is configured for `kind`.
    [[nodiscard]] bool hasRefLambdaFor(SdpaBwdOutputKind kind) const
    {
        return refLambdaFor(kind).has_value();
    }
};

/**
 * @brief Per-element tolerance for an SDPA forward output stored as half, bfloat16, or float,
 * with float accumulation, graded against a float-accumulating reference.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param params Physical parameters describing the SDPA forward output and input moments.
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if parameters are invalid, kind is unsupported, or coeffs are
 *         invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateSdpaFwdOutputTolerance(const SdpaFwdToleranceParams& params,
                                                const SdpaFwdToleranceCoefficients& coeffs = {})
{
    namespace detail_tol = hipdnn_test_sdk::utilities::dynamic_tolerance_detail;
    detail_tol::validateModeledOutputType<OutputType>();
    detail_tol::validateOpToleranceCoefficients(coeffs, "calculateSdpaFwdOutputTolerance");

    if(coeffs.refLambda.has_value() && !detail_tol::isFiniteNonNegative(*coeffs.refLambda))
    {
        throw std::invalid_argument(
            "calculateSdpaFwdOutputTolerance: refLambda must be finite and not negative.");
    }

    if(params.headDimQk == 0 || !std::isfinite(params.effectiveSeqKv) || params.effectiveSeqKv < 1.0
       || !detail_tol::isFiniteNonNegative(params.logitSpread)
       || !detail_tol::isFiniteNonNegative(params.vEffectiveRms)
       || (params.refMaxAbs.has_value() && !detail_tol::isFiniteNonNegative(*params.refMaxAbs)))
    {
        throw std::invalid_argument(
            "calculateSdpaFwdOutputTolerance: headDimQk must be >= 1, effectiveSeqKv must be "
            "finite and >= 1.0, and logitSpread, vEffectiveRms, and refMaxAbs must be finite "
            "and not negative.");
    }

    constexpr double OUTPUT_ROUNDING_MARGIN = 2.0;
    constexpr double SOFTMAX_LOG_FACTOR = 4.0;
    constexpr double FP8_P_QUANT_STEP = 0.0625;
    const double u32 = std::ldexp(1.0, -24);
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double c
        = coeffs.summationOrder.value_or(detail_tol::defaultSummationOrder<OutputType>());
    const double lambda = detail_tol::resolveOpLambda(0.0, params.effectiveSeqKv, coeffs);
    const double lamEps = (lambda == 0.0) ? 0.0 : lambda * eps;

    const auto dqk = static_cast<double>(params.headDimQk);
    const double sEff = params.effectiveSeqKv;
    const double sigmaS = params.logitSpread;
    const double rmsV = params.vEffectiveRms;
    const double deltaS = c * std::sqrt(dqk) * u32 * std::max(sigmaS, 1.0);
    const double logS = std::log2(sEff + 1.0);
    const double logSkv = std::log(std::max(2.0, sEff));
    const double nEff
        = std::max(1.0, 1.0 + (sEff - 1.0) * std::exp(-sigmaS * std::sqrt(2.0 * logSkv)));
    const double sigmaO = rmsV / std::sqrt(nEff);
    const double sqrtSEffU32 = std::sqrt(sEff) * u32;

    AbsRelTolerance tol;
    switch(params.kind)
    {
    case SdpaOutputKind::O:
    {
        const double alpha = std::min(1.0, 1.0 / std::sqrt(nEff));
        const double fp8PTerm = params.hasFp8SoftmaxQuantization ? (FP8_P_QUANT_STEP * rmsV) : 0.0;
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sqrtSEffU32;
        }
        const double floorPhys = alpha * deltaS * rmsV + SOFTMAX_LOG_FACTOR * logS * u32 * rmsV
                                 + c * sqrtSEffU32 * sigmaO + fp8PTerm + minNormal;
        tol.atol = sdpa_detail::resolveHybridAtol(floorPhys,
                                                  rmsV,
                                                  eps,
                                                  lambda,
                                                  coeffs.lambda.has_value(),
                                                  coeffs.refLambda,
                                                  params.refMaxAbs);
        break;
    }
    case SdpaOutputKind::STATS:
    {
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * u32;
        }
        tol.atol = deltaS + SOFTMAX_LOG_FACTOR * logS * u32 + lamEps + minNormal;
        break;
    }
    case SdpaOutputKind::MAX:
    {
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        tol.atol = deltaS + lamEps + minNormal;
        break;
    }
    case SdpaOutputKind::SUM_EXP:
    {
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps + c * sqrtSEffU32 + u32;
        tol.atol = (c * sqrtSEffU32 + deltaS + lamEps) * nEff + minNormal;
        break;
    }
    default:
        throw std::invalid_argument("calculateSdpaFwdOutputTolerance: unsupported SdpaOutputKind.");
    }

    detail_tol::validateAbsRelTolerance<OutputType>(tol, "calculateSdpaFwdOutputTolerance");
    return tol;
}

/**
 * @brief Per-element tolerance for an SDPA backward output stored as half, bfloat16, or float,
 * with float accumulation, graded against a float-accumulating reference.
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param params Physical parameters describing the SDPA backward output and input moments.
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if parameters are invalid, kind is unsupported, or coeffs are
 *         invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateSdpaBwdOutputTolerance(const SdpaBwdToleranceParams& params,
                                                const SdpaBwdToleranceCoefficients& coeffs = {})
{
    namespace detail_tol = hipdnn_test_sdk::utilities::dynamic_tolerance_detail;
    detail_tol::validateModeledOutputType<OutputType>();
    detail_tol::validateOpToleranceCoefficients(coeffs, "calculateSdpaBwdOutputTolerance");

    const auto validOptionalNonNeg = [](const std::optional<double>& v) {
        return !v.has_value() || detail_tol::isFiniteNonNegative(*v);
    };
    if(!validOptionalNonNeg(coeffs.dqLambda) || !validOptionalNonNeg(coeffs.dkLambda)
       || !validOptionalNonNeg(coeffs.dvLambda) || !validOptionalNonNeg(coeffs.dbiasLambda)
       || !validOptionalNonNeg(coeffs.dsinkLambda) || !validOptionalNonNeg(coeffs.refLambda)
       || !validOptionalNonNeg(coeffs.refDqLambda) || !validOptionalNonNeg(coeffs.refDkLambda)
       || !validOptionalNonNeg(coeffs.refDvLambda) || !validOptionalNonNeg(coeffs.refDbiasLambda)
       || !validOptionalNonNeg(coeffs.refDsinkLambda))
    {
        throw std::invalid_argument(
            "calculateSdpaBwdOutputTolerance: per-gradient and reference lambda coefficients must "
            "be finite and not negative.");
    }

    if(params.seqQ == 0 || params.seqKv == 0 || params.headDimQk == 0 || params.headDimV == 0
       || params.gqaGroupSize == 0 || params.batchSize == 0 || params.dBiasBroadcastFactor == 0
       || !detail_tol::isFiniteNonNegative(params.scale)
       || !detail_tol::isFiniteNonNegative(params.rmsQ)
       || !detail_tol::isFiniteNonNegative(params.rmsK)
       || !detail_tol::isFiniteNonNegative(params.rmsV)
       || !detail_tol::isFiniteNonNegative(params.rmsDo) || !validOptionalNonNeg(params.refMaxAbs))
    {
        throw std::invalid_argument(
            "calculateSdpaBwdOutputTolerance: dimensions, group/batch/broadcast factors must be "
            ">= 1, and scale, rmsQ, rmsK, rmsV, rmsDo, and refMaxAbs must be finite and not "
            "negative.");
    }

    constexpr double OUTPUT_ROUNDING_MARGIN = 2.0;
    constexpr double CAUSAL_DV_COL_CAP = 1.65;
    constexpr double CAUSAL_DK_COL_CAP = 2.0;
    const double u32 = std::ldexp(1.0, -24);
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double c
        = coeffs.summationOrder.value_or(detail_tol::defaultSummationOrder<OutputType>());
    const double cFloat = coeffs.summationOrder.value_or(DEFAULT_FLOAT_SUMMATION_ORDER);

    const auto resolveGradLambda = [&](SdpaBwdOutputKind kind, double size) -> double {
        std::optional<double> gradOverride;
        switch(kind)
        {
        case SdpaBwdOutputKind::DQ:
            gradOverride = coeffs.dqLambda;
            break;
        case SdpaBwdOutputKind::DK:
            gradOverride = coeffs.dkLambda;
            break;
        case SdpaBwdOutputKind::DV:
            gradOverride = coeffs.dvLambda;
            break;
        case SdpaBwdOutputKind::DBIAS:
            gradOverride = coeffs.dbiasLambda;
            break;
        case SdpaBwdOutputKind::DSINK:
            gradOverride = coeffs.dsinkLambda;
            break;
        default:
            break;
        }
        if(gradOverride.has_value())
        {
            OpToleranceCoefficients effective = coeffs;
            effective.lambda = gradOverride;
            if(effective.lambdaMax.has_value() && *effective.lambdaMax < *effective.lambda)
            {
                effective.lambdaMax = effective.lambda;
            }
            return detail_tol::resolveOpLambda(0.0, size, effective);
        }
        return detail_tol::resolveOpLambda(0.0, size, coeffs);
    };

    const auto hasGradCeiling = [&](SdpaBwdOutputKind kind) -> bool {
        if(coeffs.lambda.has_value())
        {
            return true;
        }
        switch(kind)
        {
        case SdpaBwdOutputKind::DQ:
            return coeffs.dqLambda.has_value();
        case SdpaBwdOutputKind::DK:
            return coeffs.dkLambda.has_value();
        case SdpaBwdOutputKind::DV:
            return coeffs.dvLambda.has_value();
        case SdpaBwdOutputKind::DBIAS:
            return coeffs.dbiasLambda.has_value();
        case SdpaBwdOutputKind::DSINK:
            return coeffs.dsinkLambda.has_value();
        default:
            return false;
        }
    };

    const auto applyHybridAtol = [&](double floorPhys,
                                     double sig,
                                     double lamO1,
                                     const std::optional<double>& refLam) -> double {
        return sdpa_detail::resolveHybridAtol(
            floorPhys, sig, eps, lamO1, hasGradCeiling(params.kind), refLam, params.refMaxAbs);
    };

    const auto sq = static_cast<double>(params.seqQ);
    const auto skv = static_cast<double>(params.seqKv);
    const auto dqk = static_cast<double>(params.headDimQk);
    const auto dv = static_cast<double>(params.headDimV);
    const auto g = static_cast<double>(params.gqaGroupSize);
    const auto b = static_cast<double>(params.batchSize);
    const double absScale = std::abs(params.scale);
    const double sigmaS = absScale * std::sqrt(dqk) * params.rmsQ * params.rmsK;
    const double rmsDp = std::sqrt(dv) * params.rmsDo * params.rmsV;
    const double dsCancel = cFloat * std::sqrt(dv) * u32 * rmsDp;

    double nPeaked = 1.0;
    double nEffRow = 1.0;
    double dsSig = 0.0;
    if(params.seqKv > 1)
    {
        const double logSkv = std::log(std::max(2.0, skv));
        nPeaked = 1.0 + (skv - 1.0) * std::exp(-sigmaS * std::sqrt(2.0 * logSkv));
        nEffRow = params.hasWindowOrCausal ? std::min(nPeaked, 2.0) : std::max(2.0, nPeaked);
        dsSig = std::sqrt(1.0 / nEffRow) * (1.0 - 1.0 / std::max(nEffRow, 2.0)) * rmsDp;
    }

    const auto refLambda = coeffs.refLambdaFor(params.kind);
    AbsRelTolerance tol;
    switch(params.kind)
    {
    case SdpaBwdOutputKind::DV:
    {
        double sig = 0.0;
        if(params.seqKv == 1)
        {
            sig = std::sqrt(sq * g) * params.rmsDo;
        }
        else
        {
            const double colL2 = params.hasWindowOrCausal
                                     ? std::sqrt(std::min(sq, CAUSAL_DV_COL_CAP) * g)
                                     : std::sqrt((sq * g) / std::max(1.0, nPeaked));
            sig = std::max(colL2, std::sqrt((sq * g) / skv)) * params.rmsDo;
        }
        const double sk = std::sqrt(sq * g) * u32;
        const double lambda = resolveGradLambda(SdpaBwdOutputKind::DV, sq * g);
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sk;
        }
        const double floorPhys = c * sk * sig + minNormal;
        tol.atol = applyHybridAtol(floorPhys, sig, lambda, refLambda);
        break;
    }
    case SdpaBwdOutputKind::DQ:
    {
        const double sig = dsSig * params.rmsK * absScale;
        const double cancelAtol = dsCancel * params.rmsK * absScale;
        const double sk = std::sqrt(skv) * u32;
        const double lambda = resolveGradLambda(SdpaBwdOutputKind::DQ, skv);
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sk;
        }
        const double floorPhys = c * sk * sig + cancelAtol + minNormal;
        tol.atol = applyHybridAtol(floorPhys, sig, lambda, refLambda);
        break;
    }
    case SdpaBwdOutputKind::DK:
    {
        double colRows = sq;
        if(params.seqKv > 1)
        {
            colRows = params.hasWindowOrCausal ? std::min(sq, CAUSAL_DK_COL_CAP)
                                               : std::max(1.0, sq / std::max(1.0, nEffRow));
        }
        const double sig = std::sqrt(colRows * g) * dsSig * params.rmsQ * absScale;
        const double cancelAtol = std::sqrt(sq * g) * dsCancel * params.rmsQ * absScale;
        const double sk = std::sqrt(sq * g) * u32;
        const double lambda = resolveGradLambda(SdpaBwdOutputKind::DK, sq * g);
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sk;
        }
        const double floorPhys = c * sk * sig + cancelAtol + minNormal;
        tol.atol = applyHybridAtol(floorPhys, sig, lambda, refLambda);
        break;
    }
    case SdpaBwdOutputKind::DBIAS:
    {
        const auto kDb = static_cast<double>(params.dBiasBroadcastFactor);
        const double sig = std::sqrt(kDb) * std::max(dsSig, dsCancel);
        const double sk = std::sqrt(kDb) * u32;
        const double lambda = resolveGradLambda(SdpaBwdOutputKind::DBIAS, kDb);
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sk;
        }
        const double floorPhys = c * sk * sig + minNormal;
        tol.atol = applyHybridAtol(floorPhys, sig, lambda, refLambda);
        break;
    }
    case SdpaBwdOutputKind::DSINK:
    {
        const double kDs = b * sq;
        const double sig = std::sqrt(kDs) * rmsDp / std::max(1.0, nEffRow);
        const double sk = std::sqrt(kDs) * u32;
        const double lambda = resolveGradLambda(SdpaBwdOutputKind::DSINK, kDs);
        tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
        if constexpr(std::is_same_v<OutputType, float>)
        {
            tol.rtol += c * sk;
        }
        const double floorPhys = c * sk * sig + minNormal;
        tol.atol = applyHybridAtol(floorPhys, sig, lambda, refLambda);
        break;
    }
    default:
        throw std::invalid_argument(
            "calculateSdpaBwdOutputTolerance: unsupported SdpaBwdOutputKind.");
    }

    detail_tol::validateAbsRelTolerance<OutputType>(tol, "calculateSdpaBwdOutputTolerance");
    return tol;
}

} // namespace hipdnn_test_sdk::utilities::sdpa
