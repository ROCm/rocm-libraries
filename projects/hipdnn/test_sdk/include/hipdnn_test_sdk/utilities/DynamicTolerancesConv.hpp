// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

namespace hipdnn_test_sdk::utilities::conv
{

/**
 * @brief Calculates the expected tolerance for Convolution Backward Weights (WrW) operations.
 *
 * This function estimates the maximum expected error due to floating-point accumulation during the
 * computation of weight gradients. It considers the accumulation of products of inputs and output
 * gradients over the batch and spatial dimensions.
 *
 * The tolerance is calculated by simulating the accumulation process using `ComputeType` precision
 * and adding the precision loss from casting the final result to `OutputType`.
 *
 * Error Estimation Strategy:
 * - High Precision (FP32, FP64): Uses a linear worst-case bound (Classical).
 *   Error ≈ n * epsilon * maxProduct
 * - Lower Precision (FP16, BF16): Uses a statistical/probabilistic bound.
 *   Error ≈ k * sqrt(n) * epsilon * maxProduct
 *
 * It also accounts for precision loss if inputs are cast to a lower precision ComputeType.
 *
 * @tparam OutputType The data type of the output (weight gradients).
 * @tparam InputType The data type of the input tensor.
 * @tparam ComputeType The data type used for accumulation (default: float).
 * @param inputMin The minimum value in the input tensor.
 * @param inputMax The maximum value in the input tensor.
 * @param dyMin The minimum value in the output gradient tensor.
 * @param dyMax The maximum value in the output gradient tensor.
 * @param dyDims The dimensions of the output gradient tensor (dy).
 * @return The calculated tolerance value as float.
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateConvWrwTolerance(double inputMin,
                                double inputMax,
                                double dyMin,
                                double dyMax,
                                const std::vector<int64_t>& dyDims)
{
    hipdnn_test_sdk::utilities::validateComputeType<ComputeType>();

    // dyDims: [N, K, Spatial...]
    // Accumulation for weights (dw) happens over N and Spatial dimensions.
    // dw[k, c, r, s] = sum_{n, h, w} dy[n, k, h, w] * x[n, c, h+r, w+s]

    if(dyDims.empty() || dyDims.size() < 2)
    {
        throw std::invalid_argument("dyDims must have at least 2 dimensions (N, K).");
    }

    auto numberOfAccumulations = static_cast<uint64_t>(dyDims[0]); // Batch size N
    for(size_t i = 2; i < dyDims.size(); ++i)
    {
        numberOfAccumulations *= static_cast<uint64_t>(dyDims[i]); // Spatial dimensions
    }

    const double maxAbsInput = std::max(std::abs(inputMin), std::abs(inputMax));
    const double maxAbsDy = std::max(std::abs(dyMin), std::abs(dyMax));

    // Worst case product magnitude
    const double maxProduct = maxAbsInput * maxAbsDy;

    // Bound on sum(|x_i * y_i|)
    const double sumAbsProductBound = static_cast<double>(numberOfAccumulations) * maxProduct;

    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());
    const double gamma = hipdnn_test_sdk::utilities::computeGamma(numberOfAccumulations, epsilon);
    hipdnn_test_sdk::utilities::validateGamma(gamma);

    double accumulatedTolerance = gamma * sumAbsProductBound;

    // Input casting error (2 distinct inputs: x and dy)
    accumulatedTolerance
        += hipdnn_test_sdk::utilities::computeInputCastingError<InputType, ComputeType>(
            sumAbsProductBound);

    // Output casting error
    const double outputCastError
        = hipdnn_test_sdk::utilities::computeOutputCastingError<OutputType, ComputeType>(
            sumAbsProductBound);

    const double totalTolerance = accumulatedTolerance + outputCastError;

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(totalTolerance);

    return static_cast<float>(totalTolerance);
}

/**
 * @brief Calculates the expected tolerance for Convolution Backward Data (DGrad) operations.
 *
 * This function estimates the maximum expected error due to floating-point accumulation during the
 * computation of input gradients. It considers the accumulation of products of output gradients
 * and filter weights over the output channels and spatial filter dimensions.
 *
 * The tolerance is calculated by simulating the accumulation process using `ComputeType` precision
 * and adding the precision loss from casting the final result to `OutputType`.
 *
 * Error Estimation Strategy:
 * - High Precision (FP32, FP64): Uses a linear worst-case bound (Classical).
 *   Error ≈ n * epsilon * maxProduct
 * - Lower Precision (FP16, BF16): Uses a statistical/probabilistic bound.
 *   Error ≈ k * sqrt(n) * epsilon * maxProduct
 *
 * It also accounts for precision loss if inputs are cast to a lower precision ComputeType.
 *
 * @tparam OutputType The data type of the output (input gradients dx).
 * @tparam InputType The data type of the input tensors (dy and w).
 * @tparam ComputeType The data type used for accumulation (default: float).
 * @param dyMin The minimum value in the output gradient tensor (dy).
 * @param dyMax The maximum value in the output gradient tensor (dy).
 * @param wMin The minimum value in the filter weights tensor (w).
 * @param wMax The maximum value in the filter weights tensor (w).
 * @param wDims The dimensions of the filter weights tensor (w): [K, C, R, S] or [K, C, D, R, S].
 * @return The calculated tolerance value as float.
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateConvDgradTolerance(
    double dyMin, double dyMax, double wMin, double wMax, const std::vector<int64_t>& wDims)
{
    hipdnn_test_sdk::utilities::validateComputeType<ComputeType>();

    // wDims: [K, C, Spatial...] for 1D: [K, C, W], 2D: [K, C, R, S], 3D: [K, C, D, R, S]
    // Accumulation for input gradients (dx) happens over K (output channels) and Spatial filter dimensions.
    // dx[n, c, h, w] = sum_{k, r, s} dy[n, k, p, q] * w[k, c, r, s]

    if(wDims.empty() || wDims.size() < 3)
    {
        throw std::invalid_argument(
            "wDims must have at least 3 dimensions for convolution [K, C, Spatial...].");
    }

    // Number of accumulations = K * (product of spatial dimensions)
    // For 2D: K * R * S
    // For 3D: K * D * R * S
    auto numberOfAccumulations = static_cast<uint64_t>(wDims[0]); // K (output channels)
    for(size_t i = 2; i < wDims.size(); ++i)
    {
        numberOfAccumulations *= static_cast<uint64_t>(wDims[i]); // Spatial dimensions
    }

    const double maxAbsDy = std::max(std::abs(dyMin), std::abs(dyMax));
    const double maxAbsW = std::max(std::abs(wMin), std::abs(wMax));

    // Worst case product magnitude
    const double maxProduct = maxAbsDy * maxAbsW;

    // Bound on sum(|dy_i * w_i|)
    const double sumAbsProductBound = static_cast<double>(numberOfAccumulations) * maxProduct;

    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());
    const double gamma = hipdnn_test_sdk::utilities::computeGamma(numberOfAccumulations, epsilon);
    hipdnn_test_sdk::utilities::validateGamma(gamma);

    double accumulatedTolerance = gamma * sumAbsProductBound;

    // Input casting error (2 distinct inputs: dy and w)
    accumulatedTolerance
        += hipdnn_test_sdk::utilities::computeInputCastingError<InputType, ComputeType>(
            sumAbsProductBound);

    // Output casting error
    const double outputCastError
        = hipdnn_test_sdk::utilities::computeOutputCastingError<OutputType, ComputeType>(
            sumAbsProductBound);

    const double totalTolerance = accumulatedTolerance + outputCastError;

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(totalTolerance);

    return static_cast<float>(totalTolerance);
}

/**
 * @brief Products summed per output element of a forward convolution: C/groups times the filter
 * volume, i.e. the product of every weight dimension but the first.
 *
 * @param wDims The dimensions of the weight/filter tensor (w), [K, C/groups, R, S, ...].
 * @return The number of products, 0 when an extent is 0 (ConvFpropErrorScale and
 * calculateConvFpropOutputTolerance reject that).
 * @throws std::invalid_argument if wDims has fewer than 2 dimensions or a negative extent.
 */
inline uint64_t convFpropAccumulationLength(const std::vector<int64_t>& wDims)
{
    // y[n, k, h, w] = sum_{c, r, s} x[n, c, h+r, w+s] * w[k, c, r, s]
    if(wDims.size() < 2)
    {
        throw std::invalid_argument("wDims must have at least 2 dimensions (K, C).");
    }
    if(std::any_of(wDims.begin(), wDims.end(), [](int64_t extent) { return extent < 0; }))
    {
        throw std::invalid_argument("wDims must not have a negative extent.");
    }

    auto numberOfAccumulations = static_cast<uint64_t>(wDims[1]); // Input channels C
    for(size_t i = 2; i < wDims.size(); ++i)
    {
        numberOfAccumulations *= static_cast<uint64_t>(wDims[i]); // Filter spatial dimensions
    }
    return numberOfAccumulations;
}

/**
 * @brief Products summed per element of dx in a convolution backward-data (dgrad): the output
 * channels of one group times the most filter taps that reach one dx element.
 *
 * Along a spatial dimension with filter extent R, stride s and dilation d, the taps r that reach
 * one dx position are those with r*d congruent to a fixed value modulo s. They repeat every
 * s / gcd(s, d) taps, so at most ceil(R / (s / gcd(s, d))) of them reach it. Padding and the
 * image border only remove taps, so this is the count of the elements that see the most.
 *
 * @param wDims The dimensions of the weight tensor, [K, C/groups, R, S, ...].
 * @param groups The number of groups (dx channels divided by wDims[1]); divides wDims[0].
 * @param stride The stride of each spatial dimension, one entry per filter dimension.
 * @param dilation The dilation of each spatial dimension, one entry per filter dimension.
 * @return The number of products, 0 when an extent is 0.
 * @throws std::invalid_argument if wDims has fewer than 2 dimensions or a negative extent,
 * groups is not positive or does not divide wDims[0], or stride or dilation has the wrong
 * length or an entry below 1.
 */
inline uint64_t convDgradAccumulationLength(const std::vector<int64_t>& wDims,
                                            int64_t groups,
                                            const std::vector<int64_t>& stride,
                                            const std::vector<int64_t>& dilation)
{
    // dx[n, c, h] = sum over k in the group of c, and over taps r with (h + pad - r*d) % s == 0,
    // of dy[n, k, (h + pad - r*d) / s] * w[k, c, r]
    if(wDims.size() < 2)
    {
        throw std::invalid_argument("wDims must have at least 2 dimensions (K, C).");
    }
    if(std::any_of(wDims.begin(), wDims.end(), [](int64_t extent) { return extent < 0; }))
    {
        throw std::invalid_argument("wDims must not have a negative extent.");
    }
    if(groups < 1 || wDims[0] % groups != 0)
    {
        throw std::invalid_argument("groups must be positive and divide the output channels.");
    }
    const size_t spatialRank = wDims.size() - 2;
    const auto atLeastOne = [](int64_t v) { return v >= 1; };
    if(stride.size() != spatialRank || dilation.size() != spatialRank
       || !std::all_of(stride.begin(), stride.end(), atLeastOne)
       || !std::all_of(dilation.begin(), dilation.end(), atLeastOne))
    {
        throw std::invalid_argument(
            "stride and dilation need one entry of at least 1 per filter dimension.");
    }

    auto numberOfAccumulations = static_cast<uint64_t>(wDims[0] / groups);
    for(size_t i = 0; i < spatialRank; ++i)
    {
        const int64_t period = stride[i] / std::gcd(stride[i], dilation[i]);
        numberOfAccumulations *= static_cast<uint64_t>((wDims[i + 2] + period - 1) / period);
    }
    return numberOfAccumulations;
}

/**
 * @brief Products summed per element of dw in a convolution backward-weights (wrw): the batch
 * size times the spatial volume of dy.
 *
 * Products that read padding are zero, so for filter taps that reach past the image border this
 * is an upper bound.
 *
 * @param dyDims The dimensions of the output-gradient tensor, [N, K, spatial...].
 * @return The number of products, 0 when an extent is 0.
 * @throws std::invalid_argument if dyDims has fewer than 2 dimensions or a negative extent.
 */
inline uint64_t convWrwAccumulationLength(const std::vector<int64_t>& dyDims)
{
    // dw[k, c, r] = sum over n and h of x[n, c, h*s + r*d - pad] * dy[n, k, h]
    if(dyDims.size() < 2)
    {
        throw std::invalid_argument("dyDims must have at least 2 dimensions (N, K).");
    }
    if(std::any_of(dyDims.begin(), dyDims.end(), [](int64_t extent) { return extent < 0; }))
    {
        throw std::invalid_argument("dyDims must not have a negative extent.");
    }

    auto numberOfAccumulations = static_cast<uint64_t>(dyDims[0]);
    for(size_t i = 2; i < dyDims.size(); ++i)
    {
        numberOfAccumulations *= static_cast<uint64_t>(dyDims[i]);
    }
    return numberOfAccumulations;
}

/**
 * @brief Calculates the expected tolerance for Convolution Forward Propagation (fprop) operations.
 *
 * This function estimates the maximum expected error due to floating-point accumulation during the
 * computation of forward convolution. It considers the accumulation of products of inputs and weights
 * over the input channels and filter spatial dimensions.
 *
 * The tolerance is calculated by simulating the accumulation process using `ComputeType` precision
 * and adding the precision loss from casting the final result to `OutputType`.
 *
 * Error Estimation Strategy:
 * - High Precision (FP32, FP64): Uses a linear worst-case bound (Classical).
 *   Error ≈ n * epsilon * maxProduct
 * - Lower Precision (FP16, BF16): Uses a statistical/probabilistic bound.
 *   Error ≈ k * sqrt(n) * epsilon * maxProduct
 *
 * It also accounts for precision loss if inputs are cast to a lower precision ComputeType.
 *
 * @tparam OutputType The data type of the output (forward convolution output).
 * @tparam InputType The data type of the input tensor.
 * @tparam ComputeType The data type used for accumulation (default: float).
 * @param inputMin The minimum value in the input tensor.
 * @param inputMax The maximum value in the input tensor.
 * @param wMin The minimum value in the weight/filter tensor.
 * @param wMax The maximum value in the weight/filter tensor.
 * @param wDims The dimensions of the weight/filter tensor (w).
 * @return The calculated tolerance value as float.
 */
template <typename OutputType, typename InputType, typename ComputeType = float>
float calculateConvFpropTolerance(
    double inputMin, double inputMax, double wMin, double wMax, const std::vector<int64_t>& wDims)
{
    hipdnn_test_sdk::utilities::validateComputeType<ComputeType>();

    // Accumulation for output (y) happens over C (input channels) and R, S (filter spatial dimensions).
    const uint64_t numberOfAccumulations = convFpropAccumulationLength(wDims);

    const double maxAbsInput = std::max(std::abs(inputMin), std::abs(inputMax));
    const double maxAbsW = std::max(std::abs(wMin), std::abs(wMax));

    // Worst case product magnitude
    const double maxProduct = maxAbsInput * maxAbsW;

    // Bound on sum(|x_i * w_i|)
    const double sumAbsProductBound = static_cast<double>(numberOfAccumulations) * maxProduct;

    const auto epsilon = static_cast<double>(std::numeric_limits<ComputeType>::epsilon());
    const double gamma = hipdnn_test_sdk::utilities::computeGamma(numberOfAccumulations, epsilon);
    hipdnn_test_sdk::utilities::validateGamma(gamma);

    double accumulatedTolerance = gamma * sumAbsProductBound;

    // Input casting error (2 distinct inputs: x and w)
    accumulatedTolerance
        += hipdnn_test_sdk::utilities::computeInputCastingError<InputType, ComputeType>(
            sumAbsProductBound);

    // Output casting error
    const double outputCastError
        = hipdnn_test_sdk::utilities::computeOutputCastingError<OutputType, ComputeType>(
            sumAbsProductBound);

    const double totalTolerance = accumulatedTolerance + outputCastError;

    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(totalTolerance);

    return static_cast<float>(totalTolerance);
}

/**
 * @brief A place in a fused graph where a value is rounded to a type with fewer bits than float,
 * which a float-computing reference does not do at that place.
 *
 * A value v rounded to a type with epsilon eps_p moves by at most half a unit in the last place,
 * eps_p / 2 * |v|, and the elements of a tensor reach about twice their root mean square, so the
 * point contributes eps_p * magnitude at its own place (tolerances.md, "Rounding points"). The
 * error reaches the graph's output multiplied by the slope of the nodes between the two.
 */
struct RoundingPoint
{
    /// Machine epsilon of the type the value is rounded to. Finite and not negative.
    double epsilon = 0.0;
    /// Typical magnitude of the value rounded (root mean square). Finite and not negative.
    double magnitude = 0.0;
    /// Largest factor by which an error in the value reaches the graph's output: 1 through an
    /// add or subtract, the largest magnitude of the scale through a multiply, and the sum over
    /// the paths when the value reaches the output by several. Finite and not negative.
    double slope = 1.0;
};

/**
 * @brief Statistics of a convolution-forward problem that set the size of its rounding error.
 *
 * Everything here is cheap to compute from the graph and the input tensors, before or after the
 * engine runs; no reference output is needed.
 */
struct ConvFpropErrorScale
{
    /// K: terms summed per output element, C/groups times the filter volume (see
    /// convFpropAccumulationLength). At least 1.
    uint64_t accumulationLength = 0;
    /// Mean of x^2 over the input tensor. Finite and not negative.
    double inputMeanSquare = 0.0;
    /// Mean of w^2 over the weight tensor. Finite and not negative.
    double weightMeanSquare = 0.0;
    /// Product, over the fused multiplies, of the largest |scale| each applies to the convolution
    /// output (1 when there is none).
    double outputScale = 1.0;
    /// The places between the convolution and the output where a value is rounded to half or
    /// bfloat16 (none for a graph whose intermediates and pointwise nodes are float).
    std::vector<RoundingPoint> roundingPoints;
};

/// Statistics of a convolution backward-data (dgrad) problem; see ConvFpropErrorScale.
struct ConvDgradErrorScale
{
    /// Terms summed per dx element (see convDgradAccumulationLength). At least 1.
    uint64_t accumulationLength = 0;
    /// Mean of dy^2 over the output-gradient tensor. Finite and not negative.
    double dyMeanSquare = 0.0;
    /// Mean of w^2 over the weight tensor. Finite and not negative.
    double weightMeanSquare = 0.0;
    /// Product of the largest |scale| of each fused multiply of the dgrad result (1 for none).
    double outputScale = 1.0;
    /// The places between the convolution and the output where a value is rounded to half or
    /// bfloat16.
    std::vector<RoundingPoint> roundingPoints;
};

/// Statistics of a convolution backward-weights (wrw) problem; see ConvFpropErrorScale.
struct ConvWrwErrorScale
{
    /// Terms summed per dw element (see convWrwAccumulationLength). At least 1.
    uint64_t accumulationLength = 0;
    /// Mean of x^2 over the input tensor. Finite and not negative.
    double inputMeanSquare = 0.0;
    /// Mean of dy^2 over the output-gradient tensor. Finite and not negative.
    double dyMeanSquare = 0.0;
    /// Product of the largest |scale| of each fused multiply of the wrw result (1 for none).
    double outputScale = 1.0;
    /// The places between the convolution and the output where a value is rounded to half or
    /// bfloat16.
    std::vector<RoundingPoint> roundingPoints;
};

/// An absolute and a relative tolerance, graded per element as |impl - ref| <= atol + rtol*|ref|.
struct AbsRelTolerance
{
    double atol = 0.0;
    double rtol = 0.0;
};

/// The summation-order coefficient of a float output when nothing sets it: the smallest whole
/// number that leaves a headroom of at least 1.5 over the largest need of any solver family
/// measured, Winograd aside (2.46 on the calibration data, see tolerances.md). An engine whose
/// solvers err more sets its own.
inline constexpr double DEFAULT_FLOAT_SUMMATION_ORDER = 4.0;

/// The relative error of each product of a three-bf16 (TF32-class) float convolution, against the
/// float product. Each float operand v is split into bf16 parts, hi = bf16(v) and lo = bf16(v - hi),
/// both rounded to nearest (bf16 keeps 8 significant bits, unit roundoff 2^-8), and the product is
/// a_hi b_hi + a_hi b_lo + a_lo b_hi. What it leaves out of a * b is a_lo b_lo and the two residuals
/// (a - a_hi - a_lo) b and a (b - b_hi - b_lo), each at most 2^-16 |a b|: at most 3 * 2^-16 per
/// product, and for operands spread over their binades about 0.31 * 2^-16 root mean square (each
/// rounding error is uniform over its half unit in the last place). This is the unit of that error.
inline constexpr double THREE_BF16_PRODUCT_ERROR = 0x1p-16;

/// The multiple of productRelativeError * sigma the reduced-precision term grants. The product
/// errors are independent with a zero mean, so their sum over the K products of one output is
/// about 0.31 * 2^-16 * sigma root mean square, and the largest of a few million outputs about
/// 5.3 times that, 1.65 * 2^-16 * sigma. 4 leaves a headroom of 2.4 over it (1.4 to 1.7 was needed
/// on the five wide-group float graphs of the TF32 grouped engine, tolerances.md).
inline constexpr double REDUCED_PRECISION_PRODUCT_MARGIN = 4.0;

/// The multiple of winogradError * sigma the Winograd term grants. winogradError is the root mean
/// square output error, over sigma, of a Winograd engine's transforms (the transformed operands
/// rounded to the I/O type, and the float sum over the channels in the transform domain); an
/// emulation of the transforms in their operation order gives at most 3.6 times it over about
/// 10^4 outputs, about 4.7 times it over a few million. 8 leaves a headroom of 1.7 (tolerances.md).
inline constexpr double WINOGRAD_MARGIN = 8.0;

/// The coefficients of the output tolerance an engine may set, for a convolution of any
/// direction; an unset one keeps the default of the output type and direction. They describe
/// kernels that need more than the SDK's allowance, which is for kernels that sum the K
/// products in float and round once.
struct ConvToleranceCoefficients
{
    /// Multiplies sqrt(K) * u32 in the summation-order term. Default: 1 for half and bfloat16,
    /// DEFAULT_FLOAT_SUMMATION_ORDER for float. Finite and positive.
    std::optional<double> summationOrder;
    /// The relative error of each product beyond the float product: 0 for an engine that
    /// multiplies in float (the default), THREE_BF16_PRODUCT_ERROR for one that splits its float
    /// operands into bf16 parts. Finite and not negative.
    double productRelativeError = 0.0;
    /// The output error of a Winograd engine's transforms over sigma, root mean square: 0 for an
    /// engine that convolves directly (the default). Finite and not negative.
    double winogradError = 0.0;
    /// The allowance of the intermediates and partial results, in units of eps * sigma0. When set
    /// it replaces the SDK's allowance of the direction and output type.
    /// Finite and not negative.
    std::optional<double> lambda;
    /// Added to lambda per K^(1/4), for kernels that split a longer reduction into more parts
    /// whose partial results they add in the output type. Unset counts as 0. Finite and not
    /// negative, and only together with lambda.
    std::optional<double> lambdaPerQuarticRootK;
    /// Ceiling of the allowance lambda + lambdaPerQuarticRootK * K^(1/4). A split-K kernel's
    /// need follows its split count, which is bounded (MIOpen caps it at 128), while K^(1/4)
    /// is not. Unset is no ceiling. Finite and not negative, not below lambda, and only
    /// together with lambda.
    std::optional<double> lambdaMax;
};

namespace detail
{

enum class ConvDirection
{
    FPROP,
    DGRAD,
    WRW,
};

/// The allowance of the model per direction and output type when the engine sets none: lambda
/// covers intermediates and partial results, in units of eps * sigma0; summationOrder is c, in
/// units of sqrt(K) * u32. Both are flat in K.
///
/// These are the allowance of kernels that sum the K products in float and round once. What such
/// a kernel does not do is an engine's own allowance, set through ConvToleranceCoefficients (in
/// its TOML), which replaces lambda and is priced on sigma0 all the same: Winograd, split-K
/// kernels that add their partial results in the output type, and operands rounded below the io
/// type.
///
/// A kernel that sums the K products in float and rounds once needs no lambda for half or
/// bfloat16: the rounding of two floats a and b to the output type differs by at most
/// |a - b| + one unit in the last place, and the tolerance already has 2 * eps * |ref| and the
/// summation term for that. The largest need of a conforming kernel was measured on MIOpen's
/// GEMM, CK, naive and non-split xdlops solvers, with each output's solver taken from the
/// MIOpen log of the same run, at a headroom of 1: at most 0.01 in every half and bfloat16
/// group, and none for float forward and wrw. Float dgrad needs 0.7 at a headroom of 1.5
/// (GEMM-based 1x1 stride-1 solver, K = 512), so its lambda is 1.
///
///   lambda (c)    float     half      bfloat16
///   forward       0 (4)     0 (1)     0 (1)
///   dgrad         1 (4)     0 (1)     0 (1)
///   wrw           0 (4)     0 (1)     0 (1)
struct ConvToleranceAllowances
{
    double intermediateLambda = 0.0;
    double summationOrder = 1.0;
};

template <ConvDirection Direction, typename OutputType>
constexpr ConvToleranceAllowances convToleranceAllowances()
{
    static_assert(std::is_same_v<OutputType, half> || std::is_same_v<OutputType, bfloat16>
                      || std::is_same_v<OutputType, float>,
                  "the convolution output tolerance models half, bfloat16 and float outputs only");
    if constexpr(std::is_same_v<OutputType, float>)
    {
        return {Direction == ConvDirection::DGRAD ? 1.0 : 0.0, DEFAULT_FLOAT_SUMMATION_ORDER};
    }
    else
    {
        return {0.0, 1.0};
    }
}

/// The statistics of the two tensors whose products a convolution sums, and what happens to the
/// sum after it.
struct ConvOutputStatistics
{
    uint64_t accumulationLength = 0;
    double firstMeanSquare = 0.0;
    double secondMeanSquare = 0.0;
    double outputScale = 1.0;
    const std::vector<RoundingPoint>* roundingPoints = nullptr;
};

/// The model every direction shares; see calculateConvFpropOutputTolerance().
template <ConvDirection Direction, typename OutputType>
AbsRelTolerance convOutputTolerance(const ConvOutputStatistics& s,
                                    const ConvToleranceCoefficients& coefficients,
                                    const char* caller)
{
    constexpr auto ALLOWANCES = convToleranceAllowances<Direction, OutputType>();

    const auto validMoment = [](double v) { return std::isfinite(v) && v >= 0.0; };
    const auto validAllowance
        = [&](const std::optional<double>& v) { return !v.has_value() || validMoment(*v); };
    const bool validPoints = std::all_of(
        s.roundingPoints->begin(), s.roundingPoints->end(), [&](const RoundingPoint& p) {
            return validMoment(p.epsilon) && validMoment(p.magnitude) && validMoment(p.slope);
        });
    if(coefficients.summationOrder.has_value()
       && (!std::isfinite(*coefficients.summationOrder) || !(*coefficients.summationOrder > 0.0)))
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": the summation-order coefficient must be finite and "
                                      "positive.");
    }
    if(!validAllowance(coefficients.lambda) || !validAllowance(coefficients.lambdaPerQuarticRootK)
       || !validAllowance(coefficients.lambdaMax))
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": the lambda coefficients must be finite and not "
                                      "negative.");
    }
    if((coefficients.lambdaPerQuarticRootK.has_value() || coefficients.lambdaMax.has_value())
       && !coefficients.lambda.has_value())
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": lambdaPerQuarticRootK and lambdaMax need lambda: they "
                                      "adjust it.");
    }
    if(coefficients.lambdaMax.has_value() && coefficients.lambda.has_value()
       && *coefficients.lambdaMax < *coefficients.lambda)
    {
        throw std::invalid_argument(std::string(caller) + ": lambdaMax must not be below lambda.");
    }
    if(!validMoment(coefficients.productRelativeError))
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": the product relative error must be finite and not "
                                      "negative.");
    }
    if(!validMoment(coefficients.winogradError))
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": the Winograd error must be finite and not negative.");
    }
    if(s.accumulationLength == 0 || !validMoment(s.firstMeanSquare)
       || !validMoment(s.secondMeanSquare) || !std::isfinite(s.outputScale) || !validPoints)
    {
        throw std::invalid_argument(std::string(caller)
                                    + ": the error scale needs a nonzero accumulationLength, "
                                      "finite non-negative mean squares, a finite outputScale "
                                      "and finite non-negative rounding points.");
    }

    constexpr double OUTPUT_ROUNDING_MARGIN = 2.0;
    constexpr double ROUNDING_POINT_MARGIN = 1.0;
    const double floatUnitRoundoff = std::ldexp(1.0, -24);

    const auto eps = static_cast<double>(std::numeric_limits<OutputType>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<OutputType>::min());
    const auto k = static_cast<double>(s.accumulationLength);
    // sigma0 is the root mean square of a sum of K independent zero-mean products a*b:
    // sqrt(K * E[a^2] * E[b^2]). It sizes the allowance of the SDK.
    const double sigma0
        = std::sqrt(k * s.firstMeanSquare * s.secondMeanSquare) * std::abs(s.outputScale);
    // Each field is valid on its own, but k * firstMeanSquare can overflow to infinity while
    // secondMeanSquare or outputScale is 0: infinity times 0 is NaN, which no range check
    // rejects, and a NaN atol fails every comparison.
    if(std::isnan(sigma0))
    {
        throw std::overflow_error(std::string(caller)
                                  + ": the typical output magnitude is not a number (the "
                                    "product of the statistics overflows against a zero "
                                    "factor).");
    }

    double roundingPointError = 0.0;
    for(const auto& point : *s.roundingPoints)
    {
        roundingPointError += point.slope * point.epsilon * point.magnitude;
    }

    // The summation-order error of a float output is relative to the partial sums, which are
    // about the size of the output or larger: the same coefficient on |ref| as on sigma0. For
    // half and bfloat16 that term is below 1 % of the rounding of the output and is left out.
    const double summationOrder = coefficients.summationOrder.value_or(ALLOWANCES.summationOrder);
    const double summationError = summationOrder * std::sqrt(k) * floatUnitRoundoff;

    // The allowance of the intermediates and partial results, in units of eps * sigma0. An
    // engine's replaces the SDK's whole.
    double lambda = ALLOWANCES.intermediateLambda;
    if(coefficients.lambda.has_value())
    {
        const double quarticRootK = std::sqrt(std::sqrt(k));
        lambda = *coefficients.lambda
                 + coefficients.lambdaPerQuarticRootK.value_or(0.0) * quarticRootK;
        if(coefficients.lambdaMax.has_value())
        {
            lambda = std::min(lambda, *coefficients.lambdaMax);
        }
    }

    AbsRelTolerance tolerance;
    tolerance.rtol = OUTPUT_ROUNDING_MARGIN * eps;
    if constexpr(std::is_same_v<OutputType, float>)
    {
        tolerance.rtol += summationError;
    }
    // No allowance, no term: a sigma0 that overflowed to infinity must not turn 0 * infinity
    // into a NaN, which no range check rejects.
    const double partialResultError = lambda == 0.0 ? 0.0 : lambda * eps * sigma0;
    tolerance.atol = summationError * sigma0 + partialResultError
                     + ROUNDING_POINT_MARGIN * roundingPointError + minNormal;
    if(coefficients.productRelativeError > 0.0)
    {
        // Added only when set, so a float-multiply engine's atol is the same double as before.
        tolerance.atol
            += REDUCED_PRECISION_PRODUCT_MARGIN * coefficients.productRelativeError * sigma0;
    }
    if(coefficients.winogradError > 0.0)
    {
        // Added only when set, so a direct engine's atol is the same double as before.
        tolerance.atol += WINOGRAD_MARGIN * coefficients.winogradError * sigma0;
    }
    if(std::isnan(tolerance.atol) || !std::isfinite(tolerance.rtol))
    {
        throw std::overflow_error(std::string(caller)
                                  + ": the computed tolerance overflowed or is not a number.");
    }
    hipdnn_test_sdk::utilities::validateToleranceRange<OutputType>(tolerance.atol);
    return tolerance;
}

} // namespace detail

/**
 * @brief Per-element tolerance for a convolution-forward output stored as half, bfloat16 or
 * float, with float accumulation, graded against a float-accumulating reference.
 *
 *   |impl_i - ref_i| <= rtol * |ref_i| + atol
 *   rtol = 2 * eps                       (half, bfloat16)
 *   rtol = 2 * eps + c * sqrt(K) * u32   (float)
 *   atol = c * sqrt(K) * u32 * sigma0 + lambda(K) * eps * sigma0 + m * p * sigma0 + mw * w * sigma0
 *          + sum over the rounding points of (slope * eps_p * magnitude) + minNormal
 *   sigma0 = sqrt(K * mean(x^2) * mean(w^2)) * outputScale
 *
 * - eps is the machine epsilon of the output type, u32 the unit roundoff of float (2^-24),
 *   minNormal the smallest normal number of the output type.
 * - c is the summation-order coefficient: 1 for half and bfloat16, and for float
 *   DEFAULT_FLOAT_SUMMATION_ORDER, unless `coefficients` sets it.
 * - Without an engine lambda, lambda(K) is the SDK's allowance for the output type (1 for float
 *   dgrad, 0 for the rest), flat in K. These values are for kernels that sum
 *   the K products in float and round once: a kernel that does so needs no allowance for half
 *   or bfloat16, because the rounding of two nearby float sums to the output type differs by
 *   at most their difference plus one unit in the last place, which the 2 * eps * |ref| and
 *   summation terms already cover.
 * - With `coefficients.lambda`, lambda(K) = min(lambda + lambdaPerQuarticRootK * K^(1/4),
 *   lambdaMax) (an unset per-K coefficient is 0, an unset lambdaMax no ceiling) replaces the
 *   SDK's allowance, and is priced on sigma0 all the same. An engine whose kernels need more
 *   than the SDK's allowance (Winograd, split-K kernels that add partial results in the output
 *   type) sets its own this way.
 * - p is the relative error of each product beyond the float product (coefficients'
 *   productRelativeError: 0 unless the engine multiplies in reduced precision) and m is
 *   REDUCED_PRECISION_PRODUCT_MARGIN. With p = 0 the tolerance is the float-multiply one, bit for
 *   bit. The product errors are independent, so their sum over an output's K products is
 *   about p * sqrt(K * mean(x^2) * mean(w^2)) = p * sigma0: sqrt(K) times the size of one product,
 *   the same growth as the summation-order term.
 * - w is the output error of a Winograd engine's transforms over sigma0 (coefficients'
 *   winogradError: 0 unless the engine is one) and mw is WINOGRAD_MARGIN; w = 0 adds nothing.
 *   Both p and w come from the numerical notes the engine states, not from its TOML, and add to
 *   lambda(K) rather than replace it.
 * - sigma0 is the root mean square of an output element for independent zero-mean inputs: the
 *   partial sums cancel and it grows as sqrt(K). With a nonzero mean on the inputs the output is
 *   larger and the model does not follow it (tolerances.md, "SDK defaults and an engine's
 *   allowance").
 *
 * The terms cover the two roundings of the float result to the output type (2 * eps), the order of
 * the float summation (c * sqrt(K) * u32, on sigma0 and for float on |ref|), products formed in
 * reduced precision (m * p * sigma0), Winograd transforms (mw * w * sigma0), partial results that
 * some kernels keep in half or bfloat16 (lambda(K) * eps * sigma0), the roundings of intermediates
 * to half or bfloat16 (the rounding points; see RoundingPoint) and flushed denormals (minNormal).
 * The derivation, the calibration of lambda and c and the comparison with
 * calculateConvFpropTolerance() are in tolerances.md in the documentation of the integration
 * tests.
 *
 * @tparam OutputType half, bfloat16 or float.
 * @param scale The problem statistics; see ConvFpropErrorScale.
 * @param coefficients Engine-set coefficients; see ConvToleranceCoefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument if scale.accumulationLength is 0, a mean square is negative or
 * not finite, outputScale is not finite, a rounding point has a negative or not finite field,
 * the summation-order coefficient is not finite or not positive, lambda,
 * lambdaPerQuarticRootK or lambdaMax is negative or not finite, lambdaPerQuarticRootK or
 * lambdaMax is set without lambda, lambdaMax is below lambda, or productRelativeError or
 * winogradError is negative or not finite.
 * @throws std::overflow_error if atol exceeds the largest value of OutputType, if sigma0 or atol
 * is not a number (an overflowing or underflowing product of extreme statistics or coefficients
 * against a zero or infinite factor), or if rtol is not finite.
 */
template <typename OutputType>
AbsRelTolerance calculateConvFpropOutputTolerance(const ConvFpropErrorScale& scale,
                                                  const ConvToleranceCoefficients& coefficients
                                                  = {})
{
    return detail::convOutputTolerance<detail::ConvDirection::FPROP, OutputType>(
        {scale.accumulationLength,
         scale.inputMeanSquare,
         scale.weightMeanSquare,
         scale.outputScale,
         &scale.roundingPoints},
        coefficients,
        "calculateConvFpropOutputTolerance");
}

/**
 * @brief Per-element tolerance for a convolution backward-data (dgrad) output dx stored as half,
 * bfloat16 or float, with float accumulation, graded against a float-accumulating reference.
 *
 * The model of calculateConvFpropOutputTolerance() with dy and w in place of x and w, K from
 * convDgradAccumulationLength(), and the SDK's allowance of this direction, for kernels that sum
 * the K products in float and round once: lambda 0 for half and bfloat16 and 1 for float; c 1
 * for half and bfloat16 and DEFAULT_FLOAT_SUMMATION_ORDER for float. The float lambda covers the
 * largest need of a conforming kernel, 0.7 at a headroom of 1.5 (GEMM-based 1x1 stride-1 solver,
 * K = 512). An engine whose kernels need more (Winograd, split-K kernels that add partial
 * results in the output type, operands rounded below the io type) sets `coefficients`, priced
 * on sigma0 like the SDK's allowance.
 *
 * @tparam OutputType half, bfloat16 or float.
 * @param scale The problem statistics; see ConvDgradErrorScale.
 * @param coefficients Engine-set coefficients; see ConvToleranceCoefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument and std::overflow_error as calculateConvFpropOutputTolerance().
 */
template <typename OutputType>
AbsRelTolerance calculateConvDgradOutputTolerance(const ConvDgradErrorScale& scale,
                                                  const ConvToleranceCoefficients& coefficients
                                                  = {})
{
    return detail::convOutputTolerance<detail::ConvDirection::DGRAD, OutputType>(
        {scale.accumulationLength,
         scale.dyMeanSquare,
         scale.weightMeanSquare,
         scale.outputScale,
         &scale.roundingPoints},
        coefficients,
        "calculateConvDgradOutputTolerance");
}

/**
 * @brief Per-element tolerance for a convolution backward-weights (wrw) output dw stored as half,
 * bfloat16 or float, with float accumulation, graded against a float-accumulating reference.
 *
 * The model of calculateConvFpropOutputTolerance() with x and dy in place of x and w, K from
 * convWrwAccumulationLength(), and the SDK's allowance of this direction, for kernels that sum
 * the K products in float and round once: lambda 0 for half, bfloat16 and float; c 1 for half and
 * bfloat16 and DEFAULT_FLOAT_SUMMATION_ORDER for float. An engine whose kernels need more
 * (Winograd, split-K kernels that add partial results in the output type, more of them the
 * longer the reduction, operands rounded below the io type) sets `coefficients`, priced on
 * sigma0 like the SDK's.
 *
 * @tparam OutputType half, bfloat16 or float.
 * @param scale The problem statistics; see ConvWrwErrorScale.
 * @param coefficients Engine-set coefficients; see ConvToleranceCoefficients.
 * @return atol and rtol for an allclose comparison.
 * @throws std::invalid_argument and std::overflow_error as calculateConvFpropOutputTolerance().
 */
template <typename OutputType>
AbsRelTolerance calculateConvWrwOutputTolerance(const ConvWrwErrorScale& scale,
                                                const ConvToleranceCoefficients& coefficients = {})
{
    return detail::convOutputTolerance<detail::ConvDirection::WRW, OutputType>(
        {scale.accumulationLength,
         scale.inputMeanSquare,
         scale.dyMeanSquare,
         scale.outputScale,
         &scale.roundingPoints},
        coefficients,
        "calculateConvWrwOutputTolerance");
}

} // namespace hipdnn_test_sdk::utilities::conv
