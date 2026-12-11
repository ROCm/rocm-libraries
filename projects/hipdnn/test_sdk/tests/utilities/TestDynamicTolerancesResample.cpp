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
using namespace hipdnn_test_sdk::utilities::resample;

// =================================================================================================
// ResampleOutputToleranceFixture
// =================================================================================================

template <typename T>
class ResampleOutputToleranceFixture : public ::testing::Test
{
};

using ResampleOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(ResampleOutputToleranceFixture, ResampleOutputToleranceTypes, );

TYPED_TEST(ResampleOutputToleranceFixture, MaxpoolForwardAndSingleOverlapBackward)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());

    const auto fwdExact
        = calculateResampleFwdOutputTolerance<T>(ResampleToleranceMode::MAXPOOL, 9, 4, 3.0, true);
    EXPECT_DOUBLE_EQ(fwdExact.atol, 0.0);
    EXPECT_DOUBLE_EQ(fwdExact.rtol, 0.0);

    const auto fwdCast
        = calculateResampleFwdOutputTolerance<T>(ResampleToleranceMode::MAXPOOL, 9, 4, 3.0, false);
    EXPECT_DOUBLE_EQ(fwdCast.atol, minNormal);
    EXPECT_DOUBLE_EQ(fwdCast.rtol, 2.0 * eps);

    const auto bwdExact = calculateResampleBwdOutputTolerance<T>(
        ResampleToleranceMode::MAXPOOL, 9, 1, 4, 3.0, true);
    EXPECT_DOUBLE_EQ(bwdExact.atol, 0.0);
    EXPECT_DOUBLE_EQ(bwdExact.rtol, 0.0);

    const auto bwdCast = calculateResampleBwdOutputTolerance<T>(
        ResampleToleranceMode::MAXPOOL, 9, 1, 4, 3.0, false);
    EXPECT_DOUBLE_EQ(bwdCast.atol, minNormal);
    EXPECT_DOUBLE_EQ(bwdCast.rtol, 2.0 * eps);
}

TYPED_TEST(ResampleOutputToleranceFixture, MaxpoolMultiOverlapBackwardClosedForm)
{
    using T = TypeParam;
    constexpr uint64_t WINDOW_SIZE = 9;
    constexpr uint64_t OVERLAP = 16;
    constexpr uint64_t W_MIN = 4;
    constexpr double RMS_DY = 3.0;

    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    constexpr double SQRT_O = 4.0;
    const double sk = SQRT_O * u32;
    const double s0 = SQRT_O * RMS_DY;

    const auto tol = calculateResampleBwdOutputTolerance<T>(
        ResampleToleranceMode::MAXPOOL, WINDOW_SIZE, OVERLAP, W_MIN, RMS_DY, true);

    const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
    const double expectedAtol = c * sk * s0 + minNormal;
    EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
    EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    if constexpr(std::is_same_v<T, float>)
    {
        EXPECT_GT(tol.rtol, 2.0 * eps);
    }
    else
    {
        EXPECT_DOUBLE_EQ(tol.rtol, 2.0 * eps);
    }

    const auto doubleTol = calculateResampleBwdOutputTolerance<T>(
        ResampleToleranceMode::MAXPOOL, WINDOW_SIZE, OVERLAP, W_MIN, RMS_DY, true, true);
    const double sk53 = SQRT_O * std::ldexp(1.0, -53);
    EXPECT_NEAR(doubleTol.atol, c * sk53 * s0 + minNormal, 1e-15);
    EXPECT_LT(doubleTol.atol, tol.atol);
}

TYPED_TEST(ResampleOutputToleranceFixture, AvgpoolForwardClosedFormAndPartialWindow)
{
    using T = TypeParam;
    constexpr uint64_t WINDOW_SIZE = 16;
    constexpr uint64_t W_MIN_PARTIAL = 4;
    constexpr double RMS_IN = 6.0;

    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double u53 = std::ldexp(1.0, -53);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    const double sk32 = 4.0 * u32;

    for(const auto mode : {ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                           ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING})
    {
        const auto partialTol = calculateResampleFwdOutputTolerance<T>(
            mode, WINDOW_SIZE, W_MIN_PARTIAL, RMS_IN, true);
        const auto fullTol
            = calculateResampleFwdOutputTolerance<T>(mode, WINDOW_SIZE, WINDOW_SIZE, RMS_IN, true);

        const double expectedRtol = 2.0 * eps + c * sk32 + 2.0 * u32;
        const double expectedPartialAtol = c * sk32 * (RMS_IN / 2.0) + minNormal;
        const double expectedFullAtol = c * sk32 * (RMS_IN / 4.0) + minNormal;

        EXPECT_NEAR(partialTol.rtol, expectedRtol, 1e-15);
        EXPECT_DOUBLE_EQ(partialTol.rtol, fullTol.rtol);
        EXPECT_NEAR(partialTol.atol, expectedPartialAtol, 1e-12);
        EXPECT_NEAR(fullTol.atol, expectedFullAtol, 1e-12);
        EXPECT_GT(partialTol.atol, fullTol.atol);

        const auto doubleTol = calculateResampleFwdOutputTolerance<T>(
            mode, WINDOW_SIZE, W_MIN_PARTIAL, RMS_IN, true, true);
        EXPECT_NEAR(doubleTol.rtol, 2.0 * eps + c * 4.0 * u53 + 2.0 * u53, 1e-15);
        EXPECT_LT(doubleTol.rtol, partialTol.rtol);
        EXPECT_LT(doubleTol.atol, partialTol.atol);
    }
}

TYPED_TEST(ResampleOutputToleranceFixture, AvgpoolBackwardClosedFormAndPartialWindow)
{
    using T = TypeParam;
    constexpr uint64_t WINDOW_SIZE = 16;
    constexpr uint64_t OVERLAP = 9;
    constexpr uint64_t W_MIN_PARTIAL = 4;
    constexpr double RMS_DY = 6.0;

    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double u53 = std::ldexp(1.0, -53);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    const double sk32 = 3.0 * u32;

    for(const auto mode : {ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                           ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING})
    {
        const auto partialTol = calculateResampleBwdOutputTolerance<T>(
            mode, WINDOW_SIZE, OVERLAP, W_MIN_PARTIAL, RMS_DY, true);
        const auto fullTol = calculateResampleBwdOutputTolerance<T>(
            mode, WINDOW_SIZE, OVERLAP, WINDOW_SIZE, RMS_DY, true);

        const double expectedRtol = 2.0 * eps + c * sk32 + 2.0 * u32;
        const double expectedPartialAtol = c * sk32 * (3.0 * RMS_DY / 4.0) + minNormal;
        const double expectedFullAtol = c * sk32 * (3.0 * RMS_DY / 16.0) + minNormal;

        EXPECT_NEAR(partialTol.rtol, expectedRtol, 1e-15);
        EXPECT_DOUBLE_EQ(partialTol.rtol, fullTol.rtol);
        EXPECT_NEAR(partialTol.atol, expectedPartialAtol, 1e-12);
        EXPECT_NEAR(fullTol.atol, expectedFullAtol, 1e-12);
        EXPECT_GT(partialTol.atol, fullTol.atol);

        const auto doubleTol = calculateResampleBwdOutputTolerance<T>(
            mode, WINDOW_SIZE, OVERLAP, W_MIN_PARTIAL, RMS_DY, true, true);
        EXPECT_NEAR(doubleTol.rtol, 2.0 * eps + c * 3.0 * u53 + 2.0 * u53, 1e-15);
        EXPECT_LT(doubleTol.rtol, partialTol.rtol);
        EXPECT_LT(doubleTol.atol, partialTol.atol);
    }
}

TYPED_TEST(ResampleOutputToleranceFixture, EngineCoefficientsAdjustAllowanceAndSummationOrder)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double u32 = std::ldexp(1.0, -24);
    const double defaultC = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;

    ResampleToleranceCoefficients coeffs;
    coeffs.lambda = 2.0;
    coeffs.lambdaPerQuarticRootK = 3.0;
    coeffs.lambdaMax = 11.0;

    {
        constexpr double RMS_IN = 6.0;
        const auto base16 = calculateResampleFwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 16, 4, RMS_IN, true);
        const auto tol16 = calculateResampleFwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 16, 4, RMS_IN, true, false, coeffs);
        EXPECT_NEAR(tol16.atol - base16.atol, 8.0 * eps * (RMS_IN / 2.0), 1e-12);

        const auto base256 = calculateResampleFwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 256, 4, RMS_IN, true);
        const auto tol256 = calculateResampleFwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 256, 4, RMS_IN, true, false, coeffs);
        EXPECT_NEAR(tol256.atol - base256.atol, 11.0 * eps * (RMS_IN / 2.0), 1e-12);
    }

    {
        constexpr double RMS_DY = 6.0;
        const auto baseBwd = calculateResampleBwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING, 16, 16, 4, RMS_DY, true);
        ResampleToleranceCoefficients sumCoeffs;
        sumCoeffs.summationOrder = 8.0;
        const auto widerBwd
            = calculateResampleBwdOutputTolerance<T>(ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING,
                                                     16,
                                                     16,
                                                     4,
                                                     RMS_DY,
                                                     true,
                                                     false,
                                                     sumCoeffs);
        const double step = 8.0 - defaultC;
        const double sk = 4.0 * u32;
        EXPECT_NEAR(widerBwd.rtol - baseBwd.rtol, step * sk, 1e-15);
        EXPECT_NEAR(widerBwd.atol - baseBwd.atol, step * sk * (4.0 * RMS_DY / 4.0), 1e-12);

        const auto tolBwd256 = calculateResampleBwdOutputTolerance<T>(
            ResampleToleranceMode::MAXPOOL, 256, 256, 4, RMS_DY, true, false, coeffs);
        const auto baseBwd256 = calculateResampleBwdOutputTolerance<T>(
            ResampleToleranceMode::MAXPOOL, 256, 256, 4, RMS_DY, true);
        EXPECT_NEAR(tolBwd256.atol - baseBwd256.atol, 11.0 * eps * (16.0 * RMS_DY), 1e-12);
    }
}

TYPED_TEST(ResampleOutputToleranceFixture, InvalidInputsAndOverflowAreRejected)
{
    using T = TypeParam;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 0, 1, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 0, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 10, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                     static_cast<ResampleToleranceMode>(255), 9, 4, 1.0, true),
                 std::invalid_argument);

    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING, 0, 1, 1, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING, 9, 0, 1, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING, 9, 1, 0, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING, 9, 1, 10, 1.0, true),
                 std::invalid_argument);
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     static_cast<ResampleToleranceMode>(255), 9, 1, 4, 1.0, true),
                 std::invalid_argument);

    for(const double badRms : {-1.0, nan, inf, -inf})
    {
        EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                         ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, badRms, true),
                     std::invalid_argument);
        EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                         ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, 4, badRms, true),
                     std::invalid_argument);
    }

    ResampleToleranceCoefficients badMax;
    badMax.lambda = 3.0;
    badMax.lambdaMax = 2.0;
    EXPECT_THROW(
        calculateResampleFwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, 1.0, true, false, badMax),
        std::invalid_argument);
    EXPECT_THROW(
        calculateResampleBwdOutputTolerance<T>(
            ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, 4, 1.0, true, false, badMax),
        std::invalid_argument);

    EXPECT_THROW(calculateResampleFwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, 1e100, true),
                 std::overflow_error);
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING, 9, 4, 4, 1e100, true),
                 std::overflow_error);

    ResampleToleranceCoefficients hugeSummation;
    hugeSummation.summationOrder = 1e308;
    EXPECT_THROW(
        calculateResampleFwdOutputTolerance<T>(ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING,
                                               uint64_t{1} << 50,
                                               1,
                                               0.0,
                                               true,
                                               false,
                                               hugeSummation),
        std::overflow_error);

    ResampleToleranceCoefficients hugeLambda;
    hugeLambda.lambda = 1e308;
    hugeLambda.lambdaPerQuarticRootK = 1e308;
    EXPECT_THROW(calculateResampleBwdOutputTolerance<T>(
                     ResampleToleranceMode::MAXPOOL, 16, 16, 4, 0.0, true, false, hugeLambda),
                 std::overflow_error);
}
