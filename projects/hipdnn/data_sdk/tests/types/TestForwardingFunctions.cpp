// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types/Double.hpp>
#include <hipdnn_data_sdk/types/Float.hpp>
#include <hipdnn_data_sdk/types/Int32.hpp>
#include <hipdnn_data_sdk/types/Int64.hpp>
#include <hipdnn_data_sdk/types/Int8.hpp>
#include <hipdnn_data_sdk/types/Uint8.hpp>

#include <cmath>
#include <limits>
#include <type_traits>

// These tests verify that the forwarding functions in our namespace work correctly.
// We test by calling functions explicitly with the namespace prefix to avoid ambiguity.

class TestForwardingFunctions : public ::testing::Test
{
protected:
    static constexpr float K_TOLERANCE_F = 0.0001f;
    static constexpr double K_TOLERANCE_D = 0.0001;

    static bool nearEqual(float a, float b, float tol = K_TOLERANCE_F)
    {
        return std::fabs(a - b) <= tol;
    }

    static bool nearEqual(double a, double b, double tol = K_TOLERANCE_D)
    {
        return std::fabs(a - b) <= tol;
    }
};

// ============================================================================
// Float forwarding function tests (using explicit namespace)
// ============================================================================

TEST_F(TestForwardingFunctions, FloatAbs)
{
    EXPECT_EQ(hipdnn_data_sdk::types::abs(-5.0f), std::abs(-5.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::abs(5.0f), std::abs(5.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::abs(0.0f), std::abs(0.0f));
}

TEST_F(TestForwardingFunctions, FloatFabs)
{
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(-5.0f), std::fabs(-5.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(5.0f), std::fabs(5.0f));
}

TEST_F(TestForwardingFunctions, FloatIsnan)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isnan(std::numeric_limits<float>::quiet_NaN()),
              std::isnan(std::numeric_limits<float>::quiet_NaN()));
    EXPECT_EQ(hipdnn_data_sdk::types::isnan(1.0f), std::isnan(1.0f));
}

TEST_F(TestForwardingFunctions, FloatIsinf)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isinf(std::numeric_limits<float>::infinity()),
              std::isinf(std::numeric_limits<float>::infinity()));
    EXPECT_EQ(hipdnn_data_sdk::types::isinf(1.0f), std::isinf(1.0f));
}

TEST_F(TestForwardingFunctions, FloatSignbit)
{
    EXPECT_EQ(hipdnn_data_sdk::types::signbit(-1.0f), std::signbit(-1.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::signbit(1.0f), std::signbit(1.0f));
}

TEST_F(TestForwardingFunctions, FloatIsfinite)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isfinite(1.0f), std::isfinite(1.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::isfinite(std::numeric_limits<float>::infinity()),
              std::isfinite(std::numeric_limits<float>::infinity()));
}

TEST_F(TestForwardingFunctions, FloatCopysign)
{
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(3.0f, -1.0f), std::copysign(3.0f, -1.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(-3.0f, 1.0f), std::copysign(-3.0f, 1.0f));
}

TEST_F(TestForwardingFunctions, FloatMax)
{
    EXPECT_EQ(hipdnn_data_sdk::types::max(1.0f, 2.0f), std::fmax(1.0f, 2.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::max(2.0f, 1.0f), std::fmax(2.0f, 1.0f));
}

TEST_F(TestForwardingFunctions, FloatMin)
{
    EXPECT_EQ(hipdnn_data_sdk::types::min(1.0f, 2.0f), std::fmin(1.0f, 2.0f));
    EXPECT_EQ(hipdnn_data_sdk::types::min(2.0f, 1.0f), std::fmin(2.0f, 1.0f));
}

TEST_F(TestForwardingFunctions, FloatFloor)
{
    EXPECT_EQ(hipdnn_data_sdk::types::floor(2.7f), std::floor(2.7f));
    EXPECT_EQ(hipdnn_data_sdk::types::floor(-2.3f), std::floor(-2.3f));
}

TEST_F(TestForwardingFunctions, FloatCeil)
{
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(2.3f), std::ceil(2.3f));
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(-2.7f), std::ceil(-2.7f));
}

TEST_F(TestForwardingFunctions, FloatRound)
{
    EXPECT_EQ(hipdnn_data_sdk::types::round(2.3f), std::round(2.3f));
    EXPECT_EQ(hipdnn_data_sdk::types::round(2.7f), std::round(2.7f));
}

TEST_F(TestForwardingFunctions, FloatTrunc)
{
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(2.7f), std::trunc(2.7f));
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(-2.7f), std::trunc(-2.7f));
}

TEST_F(TestForwardingFunctions, FloatExp)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp(0.0f), std::exp(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp(1.0f), std::exp(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatLog)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log(1.0f), std::log(1.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log(2.71828f), std::log(2.71828f)));
}

TEST_F(TestForwardingFunctions, FloatSqrt)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sqrt(4.0f), std::sqrt(4.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sqrt(9.0f), std::sqrt(9.0f)));
}

TEST_F(TestForwardingFunctions, FloatRsqrt)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::rsqrt(4.0f), 1.0f / std::sqrt(4.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::rsqrt(9.0f), 1.0f / std::sqrt(9.0f)));
}

TEST_F(TestForwardingFunctions, FloatPow)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::pow(2.0f, 3.0f), std::pow(2.0f, 3.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::pow(3.0f, 2.0f), std::pow(3.0f, 2.0f)));
}

TEST_F(TestForwardingFunctions, FloatTanh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tanh(0.0f), std::tanh(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tanh(1.0f), std::tanh(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatFma)
{
    EXPECT_TRUE(
        nearEqual(hipdnn_data_sdk::types::fma(2.0f, 3.0f, 1.0f), std::fma(2.0f, 3.0f, 1.0f)));
}

TEST_F(TestForwardingFunctions, FloatExp2)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp2(2.0f), std::exp2(2.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp2(0.0f), std::exp2(0.0f)));
}

TEST_F(TestForwardingFunctions, FloatLog2)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log2(4.0f), std::log2(4.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log2(8.0f), std::log2(8.0f)));
}

TEST_F(TestForwardingFunctions, FloatLog10)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log10(10.0f), std::log10(10.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log10(100.0f), std::log10(100.0f)));
}

TEST_F(TestForwardingFunctions, FloatSin)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sin(0.0f), std::sin(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sin(1.0f), std::sin(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatCos)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cos(0.0f), std::cos(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cos(1.0f), std::cos(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatTan)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tan(0.0f), std::tan(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tan(0.5f), std::tan(0.5f)));
}

TEST_F(TestForwardingFunctions, FloatAsin)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::asin(0.0f), std::asin(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::asin(0.5f), std::asin(0.5f)));
}

TEST_F(TestForwardingFunctions, FloatAcos)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::acos(0.0f), std::acos(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::acos(0.5f), std::acos(0.5f)));
}

TEST_F(TestForwardingFunctions, FloatAtan)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::atan(0.0f), std::atan(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::atan(1.0f), std::atan(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatSinh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sinh(0.0f), std::sinh(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sinh(1.0f), std::sinh(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatCosh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cosh(0.0f), std::cosh(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cosh(1.0f), std::cosh(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatErf)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::erf(0.0f), std::erf(0.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::erf(1.0f), std::erf(1.0f)));
}

TEST_F(TestForwardingFunctions, FloatFmod)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::fmod(5.0f, 2.0f), std::fmod(5.0f, 2.0f)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::fmod(7.5f, 3.0f), std::fmod(7.5f, 3.0f)));
}

// ============================================================================
// Double forwarding function tests
// ============================================================================

TEST_F(TestForwardingFunctions, DoubleAbs)
{
    EXPECT_EQ(hipdnn_data_sdk::types::abs(-5.0), std::abs(-5.0));
    EXPECT_EQ(hipdnn_data_sdk::types::abs(5.0), std::abs(5.0));
}

TEST_F(TestForwardingFunctions, DoubleFabs)
{
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(-5.0), std::fabs(-5.0));
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(5.0), std::fabs(5.0));
}

TEST_F(TestForwardingFunctions, DoubleIsnan)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isnan(std::numeric_limits<double>::quiet_NaN()),
              std::isnan(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_EQ(hipdnn_data_sdk::types::isnan(1.0), std::isnan(1.0));
}

TEST_F(TestForwardingFunctions, DoubleSqrt)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sqrt(4.0), std::sqrt(4.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sqrt(9.0), std::sqrt(9.0)));
}

TEST_F(TestForwardingFunctions, DoubleTanh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tanh(0.0), std::tanh(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tanh(1.0), std::tanh(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleIsinf)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isinf(std::numeric_limits<double>::infinity()),
              std::isinf(std::numeric_limits<double>::infinity()));
    EXPECT_EQ(hipdnn_data_sdk::types::isinf(1.0), std::isinf(1.0));
}

TEST_F(TestForwardingFunctions, DoubleSignbit)
{
    EXPECT_EQ(hipdnn_data_sdk::types::signbit(-1.0), std::signbit(-1.0));
    EXPECT_EQ(hipdnn_data_sdk::types::signbit(1.0), std::signbit(1.0));
}

TEST_F(TestForwardingFunctions, DoubleIsfinite)
{
    EXPECT_EQ(hipdnn_data_sdk::types::isfinite(1.0), std::isfinite(1.0));
    EXPECT_EQ(hipdnn_data_sdk::types::isfinite(std::numeric_limits<double>::infinity()),
              std::isfinite(std::numeric_limits<double>::infinity()));
}

TEST_F(TestForwardingFunctions, DoubleCopysign)
{
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(3.0, -1.0), std::copysign(3.0, -1.0));
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(-3.0, 1.0), std::copysign(-3.0, 1.0));
}

TEST_F(TestForwardingFunctions, DoubleMax)
{
    EXPECT_EQ(hipdnn_data_sdk::types::max(1.0, 2.0), std::fmax(1.0, 2.0));
    EXPECT_EQ(hipdnn_data_sdk::types::max(2.0, 1.0), std::fmax(2.0, 1.0));
}

TEST_F(TestForwardingFunctions, DoubleMin)
{
    EXPECT_EQ(hipdnn_data_sdk::types::min(1.0, 2.0), std::fmin(1.0, 2.0));
    EXPECT_EQ(hipdnn_data_sdk::types::min(2.0, 1.0), std::fmin(2.0, 1.0));
}

TEST_F(TestForwardingFunctions, DoubleFloor)
{
    EXPECT_EQ(hipdnn_data_sdk::types::floor(2.7), std::floor(2.7));
    EXPECT_EQ(hipdnn_data_sdk::types::floor(-2.3), std::floor(-2.3));
}

TEST_F(TestForwardingFunctions, DoubleCeil)
{
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(2.3), std::ceil(2.3));
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(-2.7), std::ceil(-2.7));
}

TEST_F(TestForwardingFunctions, DoubleRound)
{
    EXPECT_EQ(hipdnn_data_sdk::types::round(2.3), std::round(2.3));
    EXPECT_EQ(hipdnn_data_sdk::types::round(2.7), std::round(2.7));
}

TEST_F(TestForwardingFunctions, DoubleTrunc)
{
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(2.7), std::trunc(2.7));
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(-2.7), std::trunc(-2.7));
}

TEST_F(TestForwardingFunctions, DoubleExp)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp(0.0), std::exp(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp(1.0), std::exp(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleExp2)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp2(2.0), std::exp2(2.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::exp2(0.0), std::exp2(0.0)));
}

TEST_F(TestForwardingFunctions, DoubleLog)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log(1.0), std::log(1.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log(2.71828), std::log(2.71828)));
}

TEST_F(TestForwardingFunctions, DoubleLog2)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log2(4.0), std::log2(4.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log2(8.0), std::log2(8.0)));
}

TEST_F(TestForwardingFunctions, DoubleLog10)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log10(10.0), std::log10(10.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::log10(100.0), std::log10(100.0)));
}

TEST_F(TestForwardingFunctions, DoubleRsqrt)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::rsqrt(4.0), 1.0 / std::sqrt(4.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::rsqrt(9.0), 1.0 / std::sqrt(9.0)));
}

TEST_F(TestForwardingFunctions, DoublePow)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::pow(2.0, 3.0), std::pow(2.0, 3.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::pow(3.0, 2.0), std::pow(3.0, 2.0)));
}

TEST_F(TestForwardingFunctions, DoubleSin)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sin(0.0), std::sin(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sin(1.0), std::sin(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleCos)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cos(0.0), std::cos(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cos(1.0), std::cos(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleTan)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tan(0.0), std::tan(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::tan(0.5), std::tan(0.5)));
}

TEST_F(TestForwardingFunctions, DoubleAsin)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::asin(0.0), std::asin(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::asin(0.5), std::asin(0.5)));
}

TEST_F(TestForwardingFunctions, DoubleAcos)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::acos(0.0), std::acos(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::acos(0.5), std::acos(0.5)));
}

TEST_F(TestForwardingFunctions, DoubleAtan)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::atan(0.0), std::atan(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::atan(1.0), std::atan(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleSinh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sinh(0.0), std::sinh(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::sinh(1.0), std::sinh(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleCosh)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cosh(0.0), std::cosh(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::cosh(1.0), std::cosh(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleErf)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::erf(0.0), std::erf(0.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::erf(1.0), std::erf(1.0)));
}

TEST_F(TestForwardingFunctions, DoubleFmod)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::fmod(5.0, 2.0), std::fmod(5.0, 2.0)));
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::fmod(7.5, 3.0), std::fmod(7.5, 3.0)));
}

TEST_F(TestForwardingFunctions, DoubleFma)
{
    EXPECT_TRUE(nearEqual(hipdnn_data_sdk::types::fma(2.0, 3.0, 1.0), std::fma(2.0, 3.0, 1.0)));
}

// ============================================================================
// Integer type forwarding function tests
// ============================================================================

TEST_F(TestForwardingFunctions, Int8Abs)
{
    EXPECT_EQ(hipdnn_data_sdk::types::abs(int8_t{-5}), 5);
    EXPECT_EQ(hipdnn_data_sdk::types::abs(int8_t{5}), 5);
}

TEST_F(TestForwardingFunctions, Int8Max)
{
    EXPECT_EQ(hipdnn_data_sdk::types::max(int8_t{-5}, int8_t{10}), 10);
    EXPECT_EQ(hipdnn_data_sdk::types::max(int8_t{10}, int8_t{-5}), 10);
    EXPECT_EQ(hipdnn_data_sdk::types::max(int8_t{-10}, int8_t{-5}), -5);
}

TEST_F(TestForwardingFunctions, Int8Min)
{
    EXPECT_EQ(hipdnn_data_sdk::types::min(int8_t{-5}, int8_t{10}), -5);
    EXPECT_EQ(hipdnn_data_sdk::types::min(int8_t{10}, int8_t{-5}), -5);
    EXPECT_EQ(hipdnn_data_sdk::types::min(int8_t{-10}, int8_t{-5}), -10);
}

TEST_F(TestForwardingFunctions, Uint8Max)
{
    EXPECT_EQ(hipdnn_data_sdk::types::max(uint8_t{5}, uint8_t{10}), 10);
    EXPECT_EQ(hipdnn_data_sdk::types::max(uint8_t{10}, uint8_t{5}), 10);
}

TEST_F(TestForwardingFunctions, Uint8Min)
{
    EXPECT_EQ(hipdnn_data_sdk::types::min(uint8_t{5}, uint8_t{10}), 5);
    EXPECT_EQ(hipdnn_data_sdk::types::min(uint8_t{10}, uint8_t{5}), 5);
}

TEST_F(TestForwardingFunctions, MixedTypeOverloadResolution)
{
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::pow(2.0, -23)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::fmod(5.5, 2)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::copysign(3.0, -1)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::fma(2.0, 3.0, 1)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::max(2.0, 1)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::min(2.0, 1)), double>);
    static_assert(std::is_same_v<decltype(hipdnn_data_sdk::types::pow(2.0f, -3)), float>);

    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::pow(2.0, -23), std::pow(2.0, -23));
    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::fmod(5.5, 2), std::fmod(5.5, 2.0));
    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::copysign(3.0, -1), std::copysign(3.0, -1.0));
    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::fma(2.0, 3.0, 1), std::fma(2.0, 3.0, 1.0));
    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::max(2.0, 1), 2.0);
    EXPECT_DOUBLE_EQ(hipdnn_data_sdk::types::min(2.0, 1), 1.0);
    EXPECT_FLOAT_EQ(hipdnn_data_sdk::types::pow(2.0f, -3), 0.125f);
}

TEST_F(TestForwardingFunctions, ExactLargeSqrt)
{
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(int64_t{94906265LL} * 94906265LL - 1), 94906264LL);
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(94906265LL * 94906265LL - 1), 94906264LL);
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(int64_t{94906265LL} * 94906265LL), 94906265LL);
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(std::numeric_limits<int64_t>::max()), 3037000499LL);
}

TEST_F(TestForwardingFunctions, ExactLargePow)
{
    EXPECT_EQ(hipdnn_data_sdk::types::pow(int64_t{3}, int64_t{35}), 50031545098999707LL);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(int64_t{-2}, int64_t{63}),
              std::numeric_limits<int64_t>::min());
    EXPECT_EQ(hipdnn_data_sdk::types::pow(int64_t{2}, int64_t{63}),
              std::numeric_limits<int64_t>::max());
    EXPECT_EQ(hipdnn_data_sdk::types::pow(int64_t{2}, int64_t{40}), int64_t{1} << 40);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(int64_t{2}, 40LL), int64_t{1} << 40);
    EXPECT_EQ(hipdnn_data_sdk::types::max(int64_t{1}, 2LL), 2);
}

TEST_F(TestForwardingFunctions, ExactLargeFmod)
{
    EXPECT_EQ(hipdnn_data_sdk::types::fmod((int64_t{1} << 55) + 1, int64_t{3}), 0LL);
    EXPECT_EQ(hipdnn_data_sdk::types::fmod((int64_t{1} << 55) + 2, int64_t{3}), 1LL);
    EXPECT_EQ(hipdnn_data_sdk::types::fmod((int64_t{1} << 40) + 7, int64_t{10}), 3LL);
}

TEST_F(TestForwardingFunctions, ExactLargeFma)
{
    constexpr int64_t K_MAX = std::numeric_limits<int64_t>::max();
    constexpr int64_t K_MIN = std::numeric_limits<int64_t>::min();
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MAX, int64_t{2}, -K_MAX), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, int64_t{2}, K_MAX), K_MIN);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(int64_t{1} << 20, int64_t{1} << 20, int64_t{1}),
              (int64_t{1} << 40) + 1);
}

// ============================================================================
// Signed integer (int32_t, int64_t) typed forwarding function tests
// ============================================================================

template <typename T>
class TestIntForwardingFunctions : public ::testing::Test
{
};

using SignedIntTypes = ::testing::Types<int32_t, int64_t>;
TYPED_TEST_SUITE(TestIntForwardingFunctions, SignedIntTypes, );

TYPED_TEST(TestIntForwardingFunctions, Abs)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::abs(T{-1000}), T{1000});
    EXPECT_EQ(hipdnn_data_sdk::types::abs(T{1000}), T{1000});
    EXPECT_EQ(hipdnn_data_sdk::types::abs(T{0}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, AbsOfMinimumIsUnchanged)
{
    using T = TypeParam;
    constexpr T MINIMUM = std::numeric_limits<T>::min();
    EXPECT_EQ(hipdnn_data_sdk::types::abs(MINIMUM), MINIMUM);
    EXPECT_EQ(hipdnn_data_sdk::types::abs(static_cast<T>(MINIMUM + 1)),
              std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Fabs)
{
    using T = TypeParam;
    constexpr T MINIMUM = std::numeric_limits<T>::min();
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(T{-1000}), T{1000});
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(T{1000}), T{1000});
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(MINIMUM), MINIMUM);
    EXPECT_EQ(hipdnn_data_sdk::types::fabs(static_cast<T>(MINIMUM + 1)),
              std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Isnan)
{
    using T = TypeParam;
    EXPECT_FALSE(hipdnn_data_sdk::types::isnan(T{0}));
    EXPECT_FALSE(hipdnn_data_sdk::types::isnan(std::numeric_limits<T>::min()));
    EXPECT_FALSE(hipdnn_data_sdk::types::isnan(std::numeric_limits<T>::max()));
}

TYPED_TEST(TestIntForwardingFunctions, Isinf)
{
    using T = TypeParam;
    EXPECT_FALSE(hipdnn_data_sdk::types::isinf(T{0}));
    EXPECT_FALSE(hipdnn_data_sdk::types::isinf(std::numeric_limits<T>::min()));
    EXPECT_FALSE(hipdnn_data_sdk::types::isinf(std::numeric_limits<T>::max()));
}

TYPED_TEST(TestIntForwardingFunctions, Signbit)
{
    using T = TypeParam;
    EXPECT_TRUE(hipdnn_data_sdk::types::signbit(T{-1}));
    EXPECT_TRUE(hipdnn_data_sdk::types::signbit(std::numeric_limits<T>::min()));
    EXPECT_FALSE(hipdnn_data_sdk::types::signbit(T{1}));
    EXPECT_FALSE(hipdnn_data_sdk::types::signbit(T{0}));
}

TYPED_TEST(TestIntForwardingFunctions, Isfinite)
{
    using T = TypeParam;
    EXPECT_TRUE(hipdnn_data_sdk::types::isfinite(T{0}));
    EXPECT_TRUE(hipdnn_data_sdk::types::isfinite(std::numeric_limits<T>::min()));
    EXPECT_TRUE(hipdnn_data_sdk::types::isfinite(std::numeric_limits<T>::max()));
}

TYPED_TEST(TestIntForwardingFunctions, Copysign)
{
    using T = TypeParam;
    constexpr T K_MIN = std::numeric_limits<T>::min();
    constexpr T K_MAX = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(T{3}, T{-1}), T{-3});
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(T{-3}, T{1}), T{3});
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(T{-3}, T{-1}), T{-3});
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(T{3}, T{0}), T{3});
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(K_MIN, T{1}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(K_MIN, T{0}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::copysign(K_MIN, T{-1}), K_MIN);
}

TYPED_TEST(TestIntForwardingFunctions, Max)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::max(T{-100}, T{100}), T{100});
    EXPECT_EQ(hipdnn_data_sdk::types::max(T{100}, T{-100}), T{100});
    EXPECT_EQ(
        hipdnn_data_sdk::types::max(std::numeric_limits<T>::min(), std::numeric_limits<T>::max()),
        std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Min)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::min(T{-100}, T{100}), T{-100});
    EXPECT_EQ(hipdnn_data_sdk::types::min(T{100}, T{-100}), T{-100});
    EXPECT_EQ(
        hipdnn_data_sdk::types::min(std::numeric_limits<T>::min(), std::numeric_limits<T>::max()),
        std::numeric_limits<T>::min());
}

TYPED_TEST(TestIntForwardingFunctions, Fmax)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::fmax(T{-100}, T{100}), T{100});
    EXPECT_EQ(hipdnn_data_sdk::types::fmax(T{100}, T{-100}), T{100});
}

TYPED_TEST(TestIntForwardingFunctions, Fmin)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::fmin(T{-100}, T{100}), T{-100});
    EXPECT_EQ(hipdnn_data_sdk::types::fmin(T{100}, T{-100}), T{-100});
}

TYPED_TEST(TestIntForwardingFunctions, Floor)
{
    using T = TypeParam;
    constexpr T K_LARGE = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::floor(T{-7}), T{-7});
    EXPECT_EQ(hipdnn_data_sdk::types::floor(T{7}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::floor(K_LARGE), K_LARGE);
}

TYPED_TEST(TestIntForwardingFunctions, Ceil)
{
    using T = TypeParam;
    constexpr T K_LARGE = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(T{-7}), T{-7});
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(T{7}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::ceil(K_LARGE), K_LARGE);
}

TYPED_TEST(TestIntForwardingFunctions, Round)
{
    using T = TypeParam;
    constexpr T K_LARGE = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::round(T{-7}), T{-7});
    EXPECT_EQ(hipdnn_data_sdk::types::round(T{7}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::round(K_LARGE), K_LARGE);
}

TYPED_TEST(TestIntForwardingFunctions, Trunc)
{
    using T = TypeParam;
    constexpr T K_LARGE = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(T{-7}), T{-7});
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(T{7}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::trunc(K_LARGE), K_LARGE);
}

TYPED_TEST(TestIntForwardingFunctions, Exp)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::exp(T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::exp(T{1}), T{2});
    EXPECT_EQ(hipdnn_data_sdk::types::exp(T{2}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::exp(T{-1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::exp(T{100}), std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Exp2)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::exp2(T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::exp2(T{3}), T{8});
    EXPECT_EQ(hipdnn_data_sdk::types::exp2(T{-1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::exp2(T{20}), T{1} << 20);
    EXPECT_EQ(hipdnn_data_sdk::types::exp2(T{100}), std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Log)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::log(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::log(T{10}), T{2});
    EXPECT_EQ(hipdnn_data_sdk::types::log(T{100}), T{4});
    EXPECT_EQ(hipdnn_data_sdk::types::log(T{0}), std::numeric_limits<T>::min());
    EXPECT_EQ(hipdnn_data_sdk::types::log(T{-5}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Log2)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::log2(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::log2(T{8}), T{3});
    EXPECT_EQ(hipdnn_data_sdk::types::log2(T{1000}), T{9});
    EXPECT_EQ(hipdnn_data_sdk::types::log2(T{0}), std::numeric_limits<T>::min());
    EXPECT_EQ(hipdnn_data_sdk::types::log2(T{-5}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Log10)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::log10(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::log10(T{150}), T{2});
    EXPECT_EQ(hipdnn_data_sdk::types::log10(T{999}), T{2});
    EXPECT_EQ(hipdnn_data_sdk::types::log10(T{0}), std::numeric_limits<T>::min());
    EXPECT_EQ(hipdnn_data_sdk::types::log10(T{-5}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Sqrt)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(T{16}), T{4});
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(T{17}), T{4});
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(T{0}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, SqrtOfNegativeIsZero)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(T{-1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(T{-16}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::sqrt(std::numeric_limits<T>::min()), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Rsqrt)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::rsqrt(T{1}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::rsqrt(T{4}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::rsqrt(T{100}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::rsqrt(T{0}), std::numeric_limits<T>::max());
    EXPECT_EQ(hipdnn_data_sdk::types::rsqrt(T{-1}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Pow)
{
    using T = TypeParam;
    constexpr T K_MIN = std::numeric_limits<T>::min();
    constexpr T K_MAX = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{2}, T{3}), T{8});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{3}, T{2}), T{9});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-2}, T{3}), T{-8});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{7}, T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{0}, T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{0}, T{5}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{0}, T{-1}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{1}, T{-5}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-1}, T{-3}), T{-1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-1}, T{-4}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{2}, T{-1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-2}, K_MIN), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-1}, K_MIN), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{2}, T{100}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(T{-2}, T{99}), K_MIN);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(K_MIN, T{2}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::pow(K_MIN, T{1}), K_MIN);
}

TYPED_TEST(TestIntForwardingFunctions, Sin)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::sin(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::sin(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::sin(T{-1}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Cos)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::cos(T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::cos(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::cos(T{-1}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Tan)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::tan(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::tan(T{1}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::tan(T{-1}), T{-1});
    EXPECT_EQ(hipdnn_data_sdk::types::tan(T{2}), T{-2});
}

TYPED_TEST(TestIntForwardingFunctions, Asin)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::asin(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::asin(T{1}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::asin(T{-1}), T{-1});
    EXPECT_EQ(hipdnn_data_sdk::types::asin(T{2}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::asin(T{-2}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Acos)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::acos(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::acos(T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::acos(T{-1}), T{3});
    EXPECT_EQ(hipdnn_data_sdk::types::acos(T{2}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::acos(T{-2}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Atan)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{2}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{-2}), T{-1});
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{1000}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::atan(T{-1000}), T{-1});
}

TYPED_TEST(TestIntForwardingFunctions, Sinh)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::sinh(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::sinh(T{1}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::sinh(T{-2}), T{-3});
    EXPECT_EQ(hipdnn_data_sdk::types::sinh(T{100}), std::numeric_limits<T>::max());
    EXPECT_EQ(hipdnn_data_sdk::types::sinh(T{-100}), std::numeric_limits<T>::min());
}

TYPED_TEST(TestIntForwardingFunctions, Cosh)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::cosh(T{0}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::cosh(T{1}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::cosh(T{2}), T{3});
    EXPECT_EQ(hipdnn_data_sdk::types::cosh(T{100}), std::numeric_limits<T>::max());
    EXPECT_EQ(hipdnn_data_sdk::types::cosh(T{-100}), std::numeric_limits<T>::max());
}

TYPED_TEST(TestIntForwardingFunctions, Tanh)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::tanh(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::tanh(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::tanh(T{-1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::tanh(T{20}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::tanh(T{-20}), T{-1});
}

TYPED_TEST(TestIntForwardingFunctions, Erf)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::erf(T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::erf(T{1}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::erf(T{2}), T{0});
    // erf is exactly +-1 in double precision from about 6 on
    EXPECT_EQ(hipdnn_data_sdk::types::erf(T{10}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::erf(T{-10}), T{-1});
}

TYPED_TEST(TestIntForwardingFunctions, Fmod)
{
    using T = TypeParam;
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{5}, T{2}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{7}, T{3}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{-7}, T{3}), T{-1});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{7}, T{-3}), T{1});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{6}, T{3}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(T{5}, T{0}), T{0});
    EXPECT_EQ(hipdnn_data_sdk::types::fmod(std::numeric_limits<T>::min(), T{-1}), T{0});
}

TYPED_TEST(TestIntForwardingFunctions, Fma)
{
    using T = TypeParam;
    constexpr T K_MIN = std::numeric_limits<T>::min();
    constexpr T K_MAX = std::numeric_limits<T>::max();
    EXPECT_EQ(hipdnn_data_sdk::types::fma(T{2}, T{3}, T{1}), T{7});
    EXPECT_EQ(hipdnn_data_sdk::types::fma(T{-2}, T{3}, T{4}), T{-2});
    EXPECT_EQ(hipdnn_data_sdk::types::fma(T{5}, T{0}, T{9}), T{9});
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MAX, K_MAX, K_MAX), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, K_MIN, T{0}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, K_MIN, K_MIN), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, T{1}, T{0}), K_MIN);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, T{-1}, T{0}), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MAX, T{2}, -K_MAX), K_MAX);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MIN, T{2}, K_MAX), K_MIN);
    EXPECT_EQ(hipdnn_data_sdk::types::fma(K_MAX, T{1}, T{1}), K_MAX);
}
