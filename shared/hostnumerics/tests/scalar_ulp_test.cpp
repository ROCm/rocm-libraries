// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <initializer_list>
#include <limits>

#include <roc/hostnumerics/comparison.hpp>

// Scalar ULP tutorial. Run with --gtest_filter=ScalarUlpTutorial.*.
TEST(ScalarUlpTutorial, RelativeStepAndEncodedDistance) {
    using namespace roc::hostnumerics;
    constexpr ScalarType type = ScalarType::Float32;
    const int fractionBits = ulpMantissaBits(type);
    EXPECT_EQ(fractionBits, 23);

    // Take the next value in float precision so it is exactly one FP32 encoding away.
    const float successorOfOne = std::nextafter(1.0f, 2.0f);
    EXPECT_EQ(ulpDistance(1.0f, successorOfOne, fractionBits), 1.0);
    EXPECT_EQ(encodedUlpDistance(1.0f, successorOfOne, type), 1.0);

    // At 1.5 the reference-relative step rounds the magnitude up to 2 before scaling by 2^-23.
    // The metric choice therefore changes the result of a tolerance check at 0.5.
    const float successorOfOneAndAHalf = std::nextafter(1.5f, 2.0f);
    EXPECT_EQ(ulpDistance(1.5f, successorOfOneAndAHalf, fractionBits), 0.5);
    EXPECT_EQ(encodedUlpDistance(1.5f, successorOfOneAndAHalf, type), 1.0);
}

TEST(ScalarUlp, EncodedDistanceAtZeroAndSubnormal) {
    using namespace roc::hostnumerics;
    const double tiny = std::numeric_limits<float>::denorm_min();
    EXPECT_EQ(encodedUlpDistance(0.0, tiny, ScalarType::Float32), 1.0);
    EXPECT_EQ(encodedUlpDistance(-tiny, tiny, ScalarType::Float32), 2.0);
    EXPECT_EQ(encodedUlpDistance(-0.0, 0.0, ScalarType::Float32), 0.0);
}

TEST(ScalarUlp, SmallFloatEncodings) {
    using namespace roc::hostnumerics;
    for (const ScalarType type :
         {ScalarType::Float16, ScalarType::BFloat16, ScalarType::Float4E2M1}) {
        const double midpoint = 1.0 + std::ldexp(0.5, -ulpMantissaBits(type));
        EXPECT_EQ(encodedUlpDistance(midpoint, std::nextafter(midpoint, 2.0), type), 1.0)
            << scalarTypeName(type);
    }
    EXPECT_EQ(encodedUlpDistance(1.0, 1.5, ScalarType::Float4E2M1), 1.0);
    EXPECT_EQ(encodedUlpDistance(1.0, 2.0, ScalarType::E5M3), 8.0);
}

TEST(ScalarUlp, ExponentOnlyFallback) {
    using namespace roc::hostnumerics;
    for (const ScalarType type : {ScalarType::E8M0, ScalarType::E8M0Zero}) {
        EXPECT_EQ(ulpMantissaBits(type), 0);
        EXPECT_EQ(encodedUlpDistance(2.0, 3.0, type), 0.5);
    }
}

TEST(ScalarUlp, IntegralAndNonFiniteInputs) {
    using namespace roc::hostnumerics;
    EXPECT_EQ(ulpMantissaBits(ScalarType::Int4), 0);
    EXPECT_EQ(encodedUlpDistance(-4.0, 2.0, ScalarType::Int4), 6.0);
    EXPECT_EQ(ulpMantissaBits(ScalarType::ComplexFloat64), 52);

    const double infinity = std::numeric_limits<double>::infinity();
    EXPECT_EQ(ulpDistance(infinity, infinity, 23), 0.0);
    EXPECT_EQ(encodedUlpDistance(1.0, infinity, ScalarType::Float32), infinity);
}
