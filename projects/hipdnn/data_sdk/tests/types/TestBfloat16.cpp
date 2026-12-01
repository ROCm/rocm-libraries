// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/// @file TestBfloat16.cpp
/// @brief Type-specific tests for bfloat16.
///
/// Common tests (type properties, construction, arithmetic, comparison, math functions,
/// numeric_limits) are in TestPortableTypes.cpp. This file contains bfloat16-specific
/// tests for rounding modes, truncation, and specific numeric_limits values.

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

using hipdnn_data_sdk::types::bfloat16;
using namespace hipdnn_data_sdk::types;

class TestBfloat16 : public ::testing::Test
{
protected:
    static constexpr float K_TOLERANCE = 0.01f;

    static bool nearEqual(float a, float b, float tol = K_TOLERANCE)
    {
        return hipdnn_data_sdk::types::fabs(a - b) <= tol;
    }

    static bool nearEqual(bfloat16 a, bfloat16 b, float tol = K_TOLERANCE)
    {
        return nearEqual(static_cast<float>(a), static_cast<float>(b), tol);
    }
};

TEST_F(TestBfloat16, RoundToNearestEvenRoundDown)
{
    // 1.0 in float32: 0x3F800000
    // Adding a small value that's less than half the bfloat16 LSB
    // bfloat16 1.0 = 0x3F80, next value = 0x3F81
    // Half the distance = 0x00008000 in the lower 16 bits
    // Value with 0x00004000 in lower bits should round down
    uint32_t floatBits = 0x3F804000;
    float f;
    std::memcpy(&f, &floatBits, sizeof(float));
    const bfloat16 bf(f);
    EXPECT_EQ(bf.data, 0x3F80);
}

TEST_F(TestBfloat16, RoundToNearestEvenRoundUp)
{
    uint32_t floatBits = 0x3F80C000;
    float f;
    std::memcpy(&f, &floatBits, sizeof(float));
    const bfloat16 bf(f);
    EXPECT_EQ(bf.data, 0x3F81);
}

TEST_F(TestBfloat16, RoundToNearestEvenTieToEven)
{
    uint32_t floatBitsEven = 0x3F808000;
    float fEven;
    std::memcpy(&fEven, &floatBitsEven, sizeof(float));
    const bfloat16 bfEven(fEven);
    EXPECT_EQ(bfEven.data, 0x3F80);

    uint32_t floatBitsOdd = 0x3F818000;
    float fOdd;
    std::memcpy(&fOdd, &floatBitsOdd, sizeof(float));
    const bfloat16 bfOdd(fOdd);
    EXPECT_EQ(bfOdd.data, 0x3F82);
}

TEST_F(TestBfloat16, TruncationVsRNE)
{
    uint32_t floatBits = 0x3F818000;
    float f;
    std::memcpy(&f, &floatBits, sizeof(float));

    const uint16_t rneResult = hipdnn_data_sdk::types::detail::float_to_bfloat16_bits_rne(f);
    EXPECT_EQ(rneResult, 0x3F82);

    const uint16_t truncResult = hipdnn_data_sdk::types::detail::float_to_bfloat16_bits_truncate(f);
    EXPECT_EQ(truncResult, 0x3F81);

    const uint16_t defaultResult = hipdnn_data_sdk::types::detail::float_to_bfloat16_bits(f);
    EXPECT_EQ(defaultResult, rneResult);
}

TEST_F(TestBfloat16, Bfloat16TruncateType)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;
    using hipdnn_data_sdk::types::Bfloat16RoundingMode;

    EXPECT_EQ(sizeof(bfloat16_truncate), 2);
    EXPECT_TRUE(std::is_trivially_copyable_v<bfloat16_truncate>);
    EXPECT_TRUE(std::is_standard_layout_v<bfloat16_truncate>);

    EXPECT_EQ(bfloat16_truncate::rounding_mode, Bfloat16RoundingMode::Truncate);
    EXPECT_EQ(bfloat16::rounding_mode, Bfloat16RoundingMode::RNE);
}

TEST_F(TestBfloat16, Bfloat16TruncateRounding)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    uint32_t floatBits = 0x3F818000;
    float f;
    std::memcpy(&f, &floatBits, sizeof(float));

    const bfloat16 rneVal(f);
    EXPECT_EQ(rneVal.data, 0x3F82);

    const bfloat16_truncate truncVal(f);
    EXPECT_EQ(truncVal.data, 0x3F81);
}

TEST_F(TestBfloat16, Bfloat16TruncateInterop)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    const bfloat16 rneVal = bfloat16::from_bits(0x4000);
    const bfloat16_truncate truncVal = rneVal;
    EXPECT_EQ(truncVal.data, rneVal.data);

    const bfloat16 backToRne = truncVal;
    EXPECT_EQ(backToRne.data, rneVal.data);

    EXPECT_EQ(static_cast<float>(rneVal), static_cast<float>(truncVal));
}

TEST_F(TestBfloat16, Bfloat16TruncateMathFunctions)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    const bfloat16_truncate a(-5.0f);
    const bfloat16_truncate b(4.0f);

    EXPECT_TRUE(nearEqual(static_cast<float>(abs(a)), 5.0f));
    EXPECT_TRUE(nearEqual(static_cast<float>(sqrt(b)), 2.0f));
    EXPECT_FALSE(isnan(a));
    EXPECT_TRUE(isfinite(a));
}

TEST_F(TestBfloat16, Bfloat16TruncateNumericLimits)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    EXPECT_TRUE(std::numeric_limits<bfloat16_truncate>::is_specialized);
    EXPECT_EQ(std::numeric_limits<bfloat16_truncate>::max().data, 0x7F7F);
    EXPECT_EQ(std::numeric_limits<bfloat16_truncate>::min().data, 0x0080);
    EXPECT_EQ(std::numeric_limits<bfloat16_truncate>::lowest().data, 0xFF7F);
}

TEST_F(TestBfloat16, Bfloat16TruncatePreservesNan)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    // NaN payloads that sit only in the low 16 bits would truncate to an infinity pattern
    for(const uint32_t floatBits : {0x7F800001u, 0x7F800BE5u, 0x7F80FFFFu, 0xFF800001u})
    {
        float f;
        std::memcpy(&f, &floatBits, sizeof(float));
        ASSERT_TRUE(std::isnan(f));

        const bfloat16_truncate truncVal(f);
        EXPECT_TRUE(isnan(truncVal)) << "float bits 0x" << std::hex << floatBits;
        EXPECT_EQ(truncVal.data & 0x8000u, (floatBits >> 16) & 0x8000u)
            << "float bits 0x" << std::hex << floatBits;
    }
}

TEST_F(TestBfloat16, Bfloat16TruncateKeepsInfinity)
{
    using hipdnn_data_sdk::types::bfloat16_truncate;

    for(const uint32_t floatBits : {0x7F800000u, 0xFF800000u})
    {
        float f;
        std::memcpy(&f, &floatBits, sizeof(float));

        const bfloat16_truncate truncVal(f);
        EXPECT_EQ(truncVal.data, static_cast<uint16_t>(floatBits >> 16))
            << "float bits 0x" << std::hex << floatBits;
        EXPECT_TRUE(isinf(truncVal)) << "float bits 0x" << std::hex << floatBits;
    }
}

TEST_F(TestBfloat16, NumericLimitsSpecificValues)
{
    // bfloat16 max is 0x7F7F = (2 - 2^-7) * 2^127 ≈ 3.3895e+38
    const bfloat16 maxVal = std::numeric_limits<bfloat16>::max();
    const auto maxFloat = static_cast<float>(maxVal);
    EXPECT_GT(maxFloat, 3.3e38f);
    EXPECT_LT(maxFloat, std::numeric_limits<float>::max());
    EXPECT_EQ(maxVal.data, 0x7F7F);

    // bfloat16 min (smallest positive normal) is 0x0080 = 2^-126 ≈ 1.175e-38
    const bfloat16 minVal = std::numeric_limits<bfloat16>::min();
    const auto minFloat = static_cast<float>(minVal);
    EXPECT_GT(minFloat, 1.1e-38f);
    EXPECT_LT(minFloat, 1.2e-38f);
    EXPECT_EQ(minVal.data, 0x0080);

    // bfloat16 lowest is -max = 0xFF7F ≈ -3.3895e+38
    const bfloat16 lowestVal = std::numeric_limits<bfloat16>::lowest();
    const auto lowestFloat = static_cast<float>(lowestVal);
    EXPECT_LT(lowestFloat, -3.3e38f);
    EXPECT_GT(lowestFloat, -std::numeric_limits<float>::max());
    EXPECT_EQ(lowestVal.data, 0xFF7F);

    // bfloat16 epsilon is 2^-7 = 0.0078125
    const bfloat16 eps = std::numeric_limits<bfloat16>::epsilon();
    const auto epsFloat = static_cast<float>(eps);
    EXPECT_TRUE(nearEqual(epsFloat, 0.0078125f, 0.0001f));
    EXPECT_EQ(eps.data, 0x3C00);

    EXPECT_EQ(static_cast<float>(std::numeric_limits<bfloat16>::round_error()), 0.5f);
}

TEST_F(TestBfloat16, ConstructLargeValues)
{
    const bfloat16 d(1e10f);
    EXPECT_TRUE(nearEqual(static_cast<float>(d), 1e10f, 1e8f));

    const bfloat16 b(3.14159265358979);
    EXPECT_TRUE(nearEqual(static_cast<float>(b), 3.14159f, 0.02f));
}

TEST_F(TestBfloat16, ConstructFromInt64)
{
    const bfloat16 d(int64_t{1000});
    EXPECT_TRUE(nearEqual(static_cast<float>(d), 1000.0f));
}

TEST_F(TestBfloat16, Pow)
{
    const bfloat16 base(2.0f);
    const bfloat16 exp(3.0f);
    EXPECT_TRUE(nearEqual(pow(base, exp), bfloat16(8.0f)));
}

TEST_F(TestBfloat16, Copysign)
{
    const bfloat16 a(3.0f);
    const bfloat16 b(-1.0f);
    EXPECT_TRUE(nearEqual(copysign(a, b), bfloat16(-3.0f)));
    EXPECT_TRUE(nearEqual(copysign(b, a), bfloat16(1.0f)));
}

TEST_F(TestBfloat16, Sin)
{
    const bfloat16 a(0.0f);
    EXPECT_TRUE(nearEqual(sin(a), bfloat16(0.0f)));
}

TEST_F(TestBfloat16, Cos)
{
    const bfloat16 a(0.0f);
    EXPECT_TRUE(nearEqual(cos(a), bfloat16(1.0f)));
}

TEST_F(TestBfloat16, Fma)
{
    const bfloat16 a(2.0f);
    const bfloat16 b(3.0f);
    const bfloat16 c(1.0f);
    EXPECT_TRUE(nearEqual(fma(a, b, c), bfloat16(7.0f)));
}
