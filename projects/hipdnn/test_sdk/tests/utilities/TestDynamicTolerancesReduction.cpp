// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace hipdnn_data_sdk::types;
using namespace hipdnn_test_sdk::utilities::reduction;

// =================================================================================================
// ReductionOutputToleranceFixture
// =================================================================================================

template <typename T>
class ReductionOutputToleranceFixture : public ::testing::Test
{
};

using ReductionOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(ReductionOutputToleranceFixture, ReductionOutputToleranceTypes, );

TYPED_TEST(ReductionOutputToleranceFixture, SelectionModesExactAndCast)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());

    for(const auto mode : {ReductionToleranceMode::MIN_OP,
                           ReductionToleranceMode::MAX_OP,
                           ReductionToleranceMode::AMAX})
    {
        const auto exactTol = calculateReductionOutputTolerance<T>(mode, 64, 3.0, true);
        EXPECT_DOUBLE_EQ(exactTol.atol, 0.0);
        EXPECT_DOUBLE_EQ(exactTol.rtol, 0.0);

        const auto exactDouble = calculateReductionOutputTolerance<T>(mode, 64, 3.0, true, true);
        EXPECT_DOUBLE_EQ(exactDouble.atol, 0.0);
        EXPECT_DOUBLE_EQ(exactDouble.rtol, 0.0);

        const auto castTol = calculateReductionOutputTolerance<T>(mode, 64, 3.0, false);
        EXPECT_DOUBLE_EQ(castTol.atol, minNormal);
        EXPECT_DOUBLE_EQ(castTol.rtol, 2.0 * eps);
    }
}

TYPED_TEST(ReductionOutputToleranceFixture, ArithmeticModesClosedForm)
{
    using T = TypeParam;
    constexpr uint64_t K = 64;
    constexpr double RMS_X = 2.0;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    constexpr double SQRT_K = 8.0;
    const double sk = SQRT_K * u32;

    {
        const auto tol
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, K, RMS_X, true);
        EXPECT_NEAR(tol.rtol, 2.0 * eps + c * sk, 1e-15);
        EXPECT_NEAR(tol.atol, c * sk * (SQRT_K * RMS_X) + minNormal, 1e-12);
    }

    {
        const auto tol
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::AVG, K, RMS_X, true);
        EXPECT_NEAR(tol.rtol, 2.0 * eps + c * sk + 2.0 * u32, 1e-15);
        EXPECT_NEAR(tol.atol, c * sk * (RMS_X / SQRT_K) + minNormal, 1e-12);
    }

    {
        const auto tol
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::NORM1, K, RMS_X, true);
        EXPECT_NEAR(tol.rtol, 2.0 * eps + c * sk, 1e-15);
        EXPECT_NEAR(tol.atol, c * sk * (static_cast<double>(K) * RMS_X) + minNormal, 1e-12);
    }

    {
        const auto tol
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::NORM2, K, RMS_X, true);
        EXPECT_NEAR(tol.rtol, 2.0 * eps + 0.5 * c * sk + 2.0 * u32, 1e-15);
        EXPECT_NEAR(tol.atol, 0.5 * c * sk * (SQRT_K * RMS_X) + minNormal, 1e-12);
    }

    for(const auto mode : {ReductionToleranceMode::MUL, ReductionToleranceMode::MUL_NO_ZEROS})
    {
        const double kTerm = c * static_cast<double>(K) * u32;
        const auto tol = calculateReductionOutputTolerance<T>(mode, K, RMS_X, true);
        EXPECT_NEAR(tol.rtol, 2.0 * eps + kTerm, 1e-15);
        EXPECT_NEAR(tol.atol, kTerm * RMS_X + minNormal, 1e-12);

        const auto smallRms = calculateReductionOutputTolerance<T>(mode, K, 0.25, true);
        EXPECT_NEAR(smallRms.atol, kTerm * 1.0 + minNormal, 1e-12);
    }
}

TYPED_TEST(ReductionOutputToleranceFixture, DoubleComputeShrinksComputeErrorTerm)
{
    using T = TypeParam;
    constexpr uint64_t K = 64;
    constexpr double RMS_X = 2.0;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u53 = std::ldexp(1.0, -53);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    const double sk53 = 8.0 * u53;

    for(const auto mode : {ReductionToleranceMode::ADD,
                           ReductionToleranceMode::AVG,
                           ReductionToleranceMode::NORM1,
                           ReductionToleranceMode::NORM2,
                           ReductionToleranceMode::MUL})
    {
        const auto singleTol = calculateReductionOutputTolerance<T>(mode, K, RMS_X, true, false);
        const auto doubleTol = calculateReductionOutputTolerance<T>(mode, K, RMS_X, true, true);
        EXPECT_LT(doubleTol.rtol, singleTol.rtol);
        EXPECT_LT(doubleTol.atol, singleTol.atol);
    }

    const auto avgDouble
        = calculateReductionOutputTolerance<T>(ReductionToleranceMode::AVG, K, RMS_X, true, true);
    EXPECT_NEAR(avgDouble.rtol, 2.0 * eps + c * sk53 + 2.0 * u53, 1e-15);
    EXPECT_NEAR(avgDouble.atol, c * sk53 * (RMS_X / 8.0) + minNormal, 1e-15);
}

TYPED_TEST(ReductionOutputToleranceFixture, EngineCoefficientsAdjustAllowanceAndSummationOrder)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double u32 = std::ldexp(1.0, -24);
    const double defaultC = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;

    {
        constexpr uint64_t K = 64;
        constexpr double RMS_X = 2.0;
        const auto base
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, K, RMS_X, true);
        ReductionToleranceCoefficients coeffs;
        coeffs.summationOrder = 8.0;
        const auto wider = calculateReductionOutputTolerance<T>(
            ReductionToleranceMode::ADD, K, RMS_X, true, false, coeffs);
        const double step = 8.0 - defaultC;
        const double sk = 8.0 * u32;
        EXPECT_NEAR(wider.rtol - base.rtol, step * sk, 1e-15);
        EXPECT_NEAR(wider.atol - base.atol, step * sk * (8.0 * RMS_X), 1e-12);
    }

    {
        ReductionToleranceCoefficients coeffs;
        coeffs.lambda = 2.0;
        coeffs.lambdaPerQuarticRootK = 3.0;
        coeffs.lambdaMax = 11.0;

        constexpr double RMS_X = 3.0;
        const auto base16
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, 16, RMS_X, true);
        const auto tol16 = calculateReductionOutputTolerance<T>(
            ReductionToleranceMode::ADD, 16, RMS_X, true, false, coeffs);
        EXPECT_NEAR(tol16.atol - base16.atol, 8.0 * eps * (4.0 * RMS_X), 1e-12);
        EXPECT_DOUBLE_EQ(tol16.rtol, base16.rtol);

        const auto base256
            = calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, 256, RMS_X, true);
        const auto tol256 = calculateReductionOutputTolerance<T>(
            ReductionToleranceMode::ADD, 256, RMS_X, true, false, coeffs);
        EXPECT_NEAR(tol256.atol - base256.atol, 11.0 * eps * (16.0 * RMS_X), 1e-12);
        EXPECT_DOUBLE_EQ(tol256.rtol, base256.rtol);
    }
}

TYPED_TEST(ReductionOutputToleranceFixture, InvalidInputsAndOverflowAreRejected)
{
    using T = TypeParam;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    EXPECT_THROW(calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, 0, 1.0, true),
                 std::invalid_argument);

    for(const double badRms : {-1.0, nan, inf, -inf})
    {
        EXPECT_THROW(
            calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, 16, badRms, true),
            std::invalid_argument);
    }

    EXPECT_THROW(calculateReductionOutputTolerance<T>(
                     static_cast<ReductionToleranceMode>(255), 16, 1.0, true),
                 std::invalid_argument);

    {
        ReductionToleranceCoefficients badOrder;
        badOrder.summationOrder = 0.0;
        EXPECT_THROW(calculateReductionOutputTolerance<T>(
                         ReductionToleranceMode::ADD, 16, 1.0, true, false, badOrder),
                     std::invalid_argument);

        ReductionToleranceCoefficients perKAlone;
        perKAlone.lambdaPerQuarticRootK = 1.0;
        EXPECT_THROW(calculateReductionOutputTolerance<T>(
                         ReductionToleranceMode::ADD, 16, 1.0, true, false, perKAlone),
                     std::invalid_argument);

        ReductionToleranceCoefficients maxBelow;
        maxBelow.lambda = 4.0;
        maxBelow.lambdaMax = 3.0;
        EXPECT_THROW(calculateReductionOutputTolerance<T>(
                         ReductionToleranceMode::ADD, 16, 1.0, true, false, maxBelow),
                     std::invalid_argument);
    }

    EXPECT_THROW(calculateReductionOutputTolerance<T>(ReductionToleranceMode::ADD, 16, 1e100, true),
                 std::overflow_error);

    {
        ReductionToleranceCoefficients hugeSummation;
        hugeSummation.summationOrder = 1e308;
        EXPECT_THROW(
            calculateReductionOutputTolerance<T>(
                ReductionToleranceMode::ADD, uint64_t{1} << 50, 0.0, true, false, hugeSummation),
            std::overflow_error);
    }

    {
        ReductionToleranceCoefficients hugeLambda;
        hugeLambda.lambda = 1e308;
        hugeLambda.lambdaPerQuarticRootK = 1e308;
        EXPECT_THROW(calculateReductionOutputTolerance<T>(
                         ReductionToleranceMode::ADD, 16, 0.0, true, false, hugeLambda),
                     std::overflow_error);
    }
}
