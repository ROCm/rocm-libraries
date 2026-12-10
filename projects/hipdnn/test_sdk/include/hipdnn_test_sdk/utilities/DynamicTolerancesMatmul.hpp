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
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

namespace hipdnn_test_sdk::utilities::matmul
{
using hipdnn_data_sdk::utilities::ITensor;

/**
 * @brief Calculates the expected tolerance for Matrix Multiplication operations.
 *
 * This function estimates the maximum expected element-wise error due to floating-point
 * accumulation during the computation of C = A × B using Higham's error analysis.
 *
 * Norm Selection: Infinity-norm (max absolute row sum)
 * =====================================================
 * We use the infinity-norm ||A||_inf = max_i (sum_j |A[i,j]|) because Higham's element-wise
 * error bound for matrix multiplication gives:
 *   max_ij |fl(C)_ij - C_ij| <= gamma_k * ||A||_inf * ||B||_inf
 *
 * This is the correct subordinate matrix norm for bounding the maximum element-wise error,
 * which is what allClose-style validation checks.
 *
 * Error Bound (Higham's Analysis):
 * =================================
 * For C = A*B where A is m×k and B is k×n:
 *   max_ij |error_ij| <= γ_k * ||A||_inf * ||B||_inf
 *
 * where γ_k is the error growth factor:
 *   - High Precision (FP32, FP64): γ_k = (2*k*u) / (1 - 2*k*u)  (linear worst-case bound)
 *   - Low Precision (FP16, BF16):  γ_k = K_SIGMA * sqrt(2*k) * u  (statistical bound, K_SIGMA=6)
 *   - u = machine epsilon for ComputeType
 *
 * The function also accounts for precision loss from input/output casting if needed.
 *
 * @tparam OutputType The data type of the output matrix C.
 * @tparam InputType The data type of the input matrices A and B.
 * @tparam ComputeType The data type used for accumulation (default: float).
 * @param a The input matrix A.
 * @param b The input matrix B.
 * @return The calculated tolerance value as float.
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateMatmulTolerance(ITensor& a, ITensor& b)
{
    hipdnn_test_sdk::utilities::validateComputeType<ComputeType>();

    // Validate tensor dimensions for matmul compatibility
    const auto& aDims = a.dims();
    const auto& bDims = b.dims();

    if(aDims.size() < 2 || bDims.size() < 2)
    {
        throw std::invalid_argument("Matrices must have at least 2 dimensions for matmul.");
    }

    // Extract reduction dimension K (last dim of A, second-to-last dim of B)
    const int64_t k = aDims[aDims.size() - 1];
    const int64_t bRows = bDims[bDims.size() - 2];

    if(k != bRows)
    {
        throw std::invalid_argument(
            "Matrix dimensions incompatible for multiplication: A columns != B rows.");
    }

    if(k <= 0)
    {
        throw std::invalid_argument("Reduction dimension k must be positive.");
    }

    const auto numberOfAccumulations = static_cast<uint64_t>(k);

    // Compute infinity-norms of input matrices (max absolute row sum)
    const double normA = hipdnn_test_sdk::utilities::computeMatrixInfNorm<InputType>(a);
    const double normB = hipdnn_test_sdk::utilities::computeMatrixInfNorm<InputType>(b);

    // Apply Higham's error bound: max_ij |error_ij| <= γ_k * ||A||_inf * ||B||_inf
    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());
    const double gamma = hipdnn_test_sdk::utilities::computeGamma(numberOfAccumulations, epsilon);
    hipdnn_test_sdk::utilities::validateGamma(gamma);

    const double signalBound = normA * normB;
    double accumulatedTolerance = gamma * signalBound;

    // Input casting error (2 distinct inputs: A and B)
    accumulatedTolerance
        += hipdnn_test_sdk::utilities::computeInputCastingError<InputType, ComputeType>(
            signalBound);

    // Output casting error
    const double outputCastError
        = hipdnn_test_sdk::utilities::computeOutputCastingError<OutputType, ComputeType>(
            signalBound);

    const double totalTolerance = accumulatedTolerance + outputCastError;

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(totalTolerance);

    return static_cast<float>(totalTolerance);
}

using hipdnn_test_sdk::utilities::AbsRelTolerance;
using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::OpToleranceCoefficients;
using hipdnn_test_sdk::utilities::RoundingPoint;
using MatmulToleranceCoefficients = hipdnn_test_sdk::utilities::OpToleranceCoefficients;

/**
 * @brief Per-element tolerance for a matmul output stored as half, bfloat16, or float, with float
 * accumulation, graded against a float-accumulating reference.
 *
 *   |impl_i - ref_i| <= rtol * |ref_i| + atol
 *   rtol = 2 * eps                       (half, bfloat16)
 *   rtol = 2 * eps + c * sqrt(K) * u32   (float)
 *   atol = c * sqrt(K) * u32 * sigma0 + lambda(K) * eps * sigma0
 *          + sum over roundingPoints of (slope * epsilon * magnitude) + minNormal
 *
 * @tparam OutputType half, bfloat16, or float.
 * @param k Reduction dimension length (must be > 0).
 * @param sigma0 Typical output magnitude (root mean square; finite and >= 0).
 * @param roundingPoints Optional intermediate rounding points from fused graphs.
 * @param coeffs Engine-set tolerance coefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if k == 0, sigma0 is negative or non-finite, any rounding point
 *         has a negative or non-finite field, or coeffs are invalid.
 * @throws std::overflow_error if atol exceeds OutputType::max(), atol is NaN, or rtol is
 *         non-finite.
 */
template <typename OutputType>
AbsRelTolerance calculateMatmulOutputTolerance(uint64_t k,
                                               double sigma0,
                                               const std::vector<RoundingPoint>& roundingPoints
                                               = {},
                                               const MatmulToleranceCoefficients& coeffs = {})
{
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateModeledOutputType<OutputType>();
    hipdnn_test_sdk::utilities::dynamic_tolerance_detail::validateOpToleranceCoefficients(
        coeffs, "calculateMatmulOutputTolerance");

    const auto validMoment = [](double v) { return std::isfinite(v) && v >= 0.0; };
    const bool validPoints
        = std::all_of(roundingPoints.begin(), roundingPoints.end(), [&](const RoundingPoint& p) {
              return validMoment(p.epsilon) && validMoment(p.magnitude) && validMoment(p.slope);
          });
    if(k == 0 || !validMoment(sigma0) || !validPoints)
    {
        throw std::invalid_argument(
            "calculateMatmulOutputTolerance: k must be positive, sigma0 must be finite and not "
            "negative, and rounding points must have finite non-negative fields.");
    }

    constexpr double OUTPUT_ROUNDING_MARGIN = 2.0;
    const double u32 = std::ldexp(1.0, -24);
    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const double c = coeffs.summationOrder.value_or(
        hipdnn_test_sdk::utilities::dynamic_tolerance_detail::defaultSummationOrder<OutputType>());
    const auto kDouble = static_cast<double>(k);
    const double summationError = c * std::sqrt(kDouble) * u32;
    const double lambda = hipdnn_test_sdk::utilities::dynamic_tolerance_detail::resolveOpLambda(
        0.0, kDouble, coeffs);

    double roundingPointError = 0.0;
    for(const auto& point : roundingPoints)
    {
        roundingPointError += point.slope * point.epsilon * point.magnitude;
    }

    AbsRelTolerance tol;
    tol.rtol = OUTPUT_ROUNDING_MARGIN * eps;
    if constexpr(std::is_same_v<OutputType, float>)
    {
        tol.rtol += summationError;
    }

    const double partialResultError = (lambda == 0.0) ? 0.0 : lambda * eps * sigma0;
    tol.atol = summationError * sigma0 + partialResultError + roundingPointError + minNormal;
    if(std::isnan(tol.atol) || !std::isfinite(tol.rtol))
    {
        throw std::overflow_error(
            "calculateMatmulOutputTolerance: the computed tolerance overflowed or is not a "
            "number.");
    }

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(tol.atol);
    return tol;
}

} // namespace hipdnn_test_sdk::utilities::matmul
