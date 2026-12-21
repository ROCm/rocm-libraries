// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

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
    // Complex FP16 and BF16 distances use the encoding of their components.
    for (const ScalarType type : {ScalarType::Float16, ScalarType::BFloat16, ScalarType::Float4E2M1,
                                  ScalarType::ComplexFloat16, ScalarType::ComplexBFloat16}) {
        const double midpoint = 1.0 + std::ldexp(0.5, -ulpMantissaBits(type));
        EXPECT_EQ(encodedUlpDistance(midpoint, std::nextafter(midpoint, 2.0), type), 1.0)
            << scalarTypeName(type);
    }
    EXPECT_EQ(encodedUlpDistance(1.0, 1.5, ScalarType::Float4E2M1), 1.0);
    EXPECT_EQ(encodedUlpDistance(1.0, 2.0, ScalarType::E4M3), 8.0);
    EXPECT_EQ(encodedUlpDistance(1.0, 2.0, ScalarType::E5M3), 8.0);
}

TEST(ScalarUlp, UnsignedSmallFloatNegativeInputs) {
    using namespace roc::hostnumerics;
    const double infinity = std::numeric_limits<double>::infinity();
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (const ScalarType type : {ScalarType::E4M3, ScalarType::E5M3}) {
        SCOPED_TRACE(scalarTypeName(type));
        EXPECT_EQ(encodedUlpDistance(-1.0, 1.0, type), infinity);
        EXPECT_EQ(encodedUlpDistance(1.0, -1.0, type), infinity);
        EXPECT_EQ(encodedUlpDistance(-1.0, 0.0, type), infinity);
        EXPECT_EQ(encodedUlpDistance(-2.0, -1.0, type), infinity);
        EXPECT_EQ(encodedUlpDistance(-tiny, 0.0, type), infinity);
        EXPECT_EQ(encodedUlpDistance(-1.0, -1.0, type), 0.0);
        EXPECT_EQ(encodedUlpDistance(-0.0, 0.0, type), 0.0);
    }
    // Encoded 1.0 is 0x38 (56) in E4M3 and 0x78 (120) in E5M3; -0.0 encodes as 0.
    EXPECT_EQ(encodedUlpDistance(-0.0, 1.0, ScalarType::E4M3), 56.0);
    EXPECT_EQ(encodedUlpDistance(-0.0, 1.0, ScalarType::E5M3), 120.0);
}

TEST(ScalarUlp, ExponentOnlyFallback) {
    using namespace roc::hostnumerics;
    const double maxDouble = std::numeric_limits<double>::max();
    for (const ScalarType type : {ScalarType::E8M0, ScalarType::E8M0Zero}) {
        SCOPED_TRACE(scalarTypeName(type));
        EXPECT_EQ(ulpMantissaBits(type), 0);
        EXPECT_EQ(encodedUlpDistance(2.0, 3.0, type), 0.5);
        EXPECT_EQ(encodedUlpDistance(maxDouble, 0.0, type), std::nextafter(1.0, 0.0));
        EXPECT_EQ(encodedUlpDistance(maxDouble, -maxDouble, type), std::nextafter(2.0, 0.0));
    }
}

TEST(ScalarUlp, RelativeDistanceAtExtremeMagnitudes) {
    using namespace roc::hostnumerics;
    const double maxDouble = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double infinity = std::numeric_limits<double>::infinity();

    // Opposite-sign DBL_MAX overflows exact - approximation; width 0 also overflows 2^1024.
    EXPECT_EQ(ulpDistance(maxDouble, -maxDouble, 52), 9007199254740991.0);
    EXPECT_EQ(ulpDistance(-maxDouble, maxDouble, 52), 9007199254740991.0);
    EXPECT_EQ(ulpDistance(maxDouble, 0.0, 52), 4503599627370495.5);
    EXPECT_EQ(ulpDistance(maxDouble, 0.0, 0), std::nextafter(1.0, 0.0));
    EXPECT_EQ(ulpDistance(maxDouble, -maxDouble, 0), std::nextafter(2.0, 0.0));
    EXPECT_EQ(ulpDistance(-maxDouble, maxDouble, 0), std::nextafter(2.0, 0.0));

    // Subnormal exact values stay finite when the ratio fits in double, even when
    // 2^(exponent - mantissaBits) would underflow to zero if materialized separately.
    EXPECT_EQ(ulpDistance(tiny, 0.0, 52), std::ldexp(1.0, 52));
    EXPECT_EQ(ulpDistance(std::ldexp(1.0, -1023), std::ldexp(1.0, -1023) + tiny, 52), 2.0);
    EXPECT_EQ(ulpDistance(tiny, 1.0, 52), infinity);
    EXPECT_EQ(ulpDistance(0.0, maxDouble, 52), infinity);
}

TEST(ScalarUlp, IntegralAndNonFiniteInputs) {
    using namespace roc::hostnumerics;
    EXPECT_EQ(ulpMantissaBits(ScalarType::Int4), 0);
    EXPECT_EQ(encodedUlpDistance(-4.0, 2.0, ScalarType::Int4), 6.0);
    EXPECT_EQ(ulpMantissaBits(ScalarType::ComplexFloat64), 52);

    const double infinity = std::numeric_limits<double>::infinity();
    const double quietNaN = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(ulpDistance(infinity, infinity, 23), 0.0);
    EXPECT_EQ(ulpDistance(infinity, -infinity, 23), infinity);
    EXPECT_EQ(ulpDistance(quietNaN, quietNaN, 23), infinity);
    EXPECT_EQ(encodedUlpDistance(1.0, infinity, ScalarType::Float32), infinity);
    EXPECT_EQ(encodedUlpDistance(quietNaN, quietNaN, ScalarType::Float32), infinity);
    EXPECT_THROW((void)encodedUlpDistance(1.0, 2.0, ScalarType::Count), std::runtime_error);
    EXPECT_THROW((void)encodedUlpDistance(1.0, 1.0, ScalarType::Count), std::runtime_error);
}
