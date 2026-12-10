// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/CpuDeviceExecutor.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/PointwiseErrorClassification.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/ReferencePointwiseBase.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace hipdnn_data_sdk::types;

template <typename Out, typename In, typename Comp>
struct TypeTriple
{
    using OutputType = Out;
    using InputType = In;
    using ComputeType = Comp;
};

// =================================================================================================
// TestCalculatePointwiseTolerance
// =================================================================================================

using namespace hipdnn_test_sdk::utilities::pointwise;

struct PointwiseToleranceTestCase
{
    double scale;
    PointwiseErrorClass errorClass;
    double expectedTolerance;

    friend std::ostream& operator<<(std::ostream& os, const PointwiseToleranceTestCase& tc)
    {
        static constexpr std::array CLASS_NAMES = {"Bitwise",
                                                   "Linear",
                                                   "Rational",
                                                   "TranscendentalFwd",
                                                   "TranscendentalBwd",
                                                   "CompositeFwd",
                                                   "CompositeBwd"};
        os << "scale: " << tc.scale
           << ", errorClass: " << CLASS_NAMES[static_cast<uint8_t>(tc.errorClass)]
           << ", expectedTolerance: " << tc.expectedTolerance;
        return os;
    }
};

template <typename T>
std::vector<PointwiseToleranceTestCase> getPointwiseToleranceTestCases();

// Float / Float / Float — C_high: Bitwise=1, Linear=2, Rational=4,
//   TransFwd=8, TransBwd=12, CompFwd=16, CompBwd=24
// tolerance = C * 2^-23 * scale, no cast errors
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<float, float, float>>()
{
    return {
        {1.0, PointwiseErrorClass::BITWISE, 1.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::LINEAR, 2.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::RATIONAL, 4.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD, 8.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_BWD, 12.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::COMPOSITE_FWD, 16.0 * std::pow(2.0, -23)},
        {1.0, PointwiseErrorClass::COMPOSITE_BWD, 24.0 * std::pow(2.0, -23)},
        // CompositeBwd with large scale: C=24, scale=100. Tol = 2400 * 2^-23
        {100.0, PointwiseErrorClass::COMPOSITE_BWD, 2400.0 * std::pow(2.0, -23)},
    };
}

// Float / Double / Float — Input downcast (double -> float): +epsilon_compute * scale
// tolerance = (C + 1) * 2^-23 * scale
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<float, double, float>>()
{
    return {
        // Bitwise: (1 + 1) * 2^-23 = 2 * 2^-23
        {1.0, PointwiseErrorClass::BITWISE, 2.0 * std::pow(2.0, -23)},
        // Linear: (2 + 1) * 2^-23 = 3 * 2^-23
        {1.0, PointwiseErrorClass::LINEAR, 3.0 * std::pow(2.0, -23)},
        // CompositeFwd: (16 + 1) * 2^-23 = 17 * 2^-23
        {1.0, PointwiseErrorClass::COMPOSITE_FWD, 17.0 * std::pow(2.0, -23)},
        // CompositeBwd: (24 + 1) * 2^-23 = 25 * 2^-23
        {1.0, PointwiseErrorClass::COMPOSITE_BWD, 25.0 * std::pow(2.0, -23)},
    };
}

// Bfloat16 / Float / Float — Output downcast (float -> bfloat16): +2^-7 * scale
// tolerance = C * 2^-23 * scale + 2^-7 * scale
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<bfloat16, float, float>>()
{
    return {
        // Bitwise: 1 * 2^-23 + 2^-7
        {1.0, PointwiseErrorClass::BITWISE, std::pow(2.0, -23) + std::pow(2.0, -7)},
        // TranscendentalFwd: 8 * 2^-23 + 2^-7
        {1.0,
         PointwiseErrorClass::TRANSCENDENTAL_FWD,
         8.0 * std::pow(2.0, -23) + std::pow(2.0, -7)},
        // TranscendentalBwd: 12 * 2^-23 + 2^-7
        {1.0,
         PointwiseErrorClass::TRANSCENDENTAL_BWD,
         12.0 * std::pow(2.0, -23) + std::pow(2.0, -7)},
        // CompositeBwd with large scale: (24 * 2^-23 + 2^-7) * 100
        {100.0,
         PointwiseErrorClass::COMPOSITE_BWD,
         100.0 * (24.0 * std::pow(2.0, -23) + std::pow(2.0, -7))},
    };
}

// Bfloat16 / Bfloat16 / Bfloat16 — C_low: Bitwise=2, Linear=4, Rational=8,
//   TransFwd=16, TransBwd=24, CompFwd=32, CompBwd=48
// tolerance = C_low * 2^-7 * scale, no cast errors
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()
{
    return {
        {1.0, PointwiseErrorClass::BITWISE, 2.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::LINEAR, 4.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::RATIONAL, 8.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD, 16.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_BWD, 24.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::COMPOSITE_FWD, 32.0 * std::pow(2.0, -7)},
        {1.0, PointwiseErrorClass::COMPOSITE_BWD, 48.0 * std::pow(2.0, -7)},
    };
}

// Half / Float / Float — Output downcast (float -> half): +2^-10 * scale
// tolerance = C * 2^-23 * scale + 2^-10 * scale
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<half, float, float>>()
{
    return {
        // Bitwise: 1 * 2^-23 + 2^-10
        {1.0, PointwiseErrorClass::BITWISE, std::pow(2.0, -23) + std::pow(2.0, -10)},
        // TranscendentalFwd: 8 * 2^-23 + 2^-10
        {1.0,
         PointwiseErrorClass::TRANSCENDENTAL_FWD,
         8.0 * std::pow(2.0, -23) + std::pow(2.0, -10)},
        // TranscendentalBwd: 12 * 2^-23 + 2^-10
        {1.0,
         PointwiseErrorClass::TRANSCENDENTAL_BWD,
         12.0 * std::pow(2.0, -23) + std::pow(2.0, -10)},
        // CompositeBwd with large scale: (24 * 2^-23 + 2^-10) * 100
        {100.0,
         PointwiseErrorClass::COMPOSITE_BWD,
         100.0 * (24.0 * std::pow(2.0, -23) + std::pow(2.0, -10))},
    };
}

// Half / Half / Half — C_low: Bitwise=2, Linear=4, Rational=8,
//   TransFwd=16, TransBwd=24, CompFwd=32, CompBwd=48
// tolerance = C_low * 2^-10 * scale, no cast errors
template <>
std::vector<PointwiseToleranceTestCase>
    getPointwiseToleranceTestCases<TypeTriple<half, half, half>>()
{
    return {
        {1.0, PointwiseErrorClass::BITWISE, 2.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::LINEAR, 4.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::RATIONAL, 8.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD, 16.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::TRANSCENDENTAL_BWD, 24.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::COMPOSITE_FWD, 32.0 * std::pow(2.0, -10)},
        {1.0, PointwiseErrorClass::COMPOSITE_BWD, 48.0 * std::pow(2.0, -10)},
    };
}

template <typename Out, typename In, typename Comp>
class TestCalculatePointwiseTolerance : public ::testing::TestWithParam<PointwiseToleranceTestCase>
{
protected:
    void verifyTolerance()
    {
        const auto& params = GetParam();

        const auto tol
            = calculatePointwiseTolerance<Out, In, Comp>(params.scale, params.errorClass);

        const auto expected = static_cast<float>(params.expectedTolerance);

        EXPECT_NEAR(tol, expected, 1e-10f);
    }
};

using TestCalculatePointwiseToleranceFp32 = TestCalculatePointwiseTolerance<float, float, float>;
TEST_P(TestCalculatePointwiseToleranceFp32, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceFp32,
    ::testing::ValuesIn(getPointwiseToleranceTestCases<TypeTriple<float, float, float>>()));

using TestCalculatePointwiseToleranceInputDouble
    = TestCalculatePointwiseTolerance<float, double, float>;
TEST_P(TestCalculatePointwiseToleranceInputDouble, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceInputDouble,
    ::testing::ValuesIn(getPointwiseToleranceTestCases<TypeTriple<float, double, float>>()));

using TestCalculatePointwiseToleranceComputeFloatBfp16
    = TestCalculatePointwiseTolerance<bfloat16, float, float>;
TEST_P(TestCalculatePointwiseToleranceComputeFloatBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceComputeFloatBfp16,
    ::testing::ValuesIn(getPointwiseToleranceTestCases<TypeTriple<bfloat16, float, float>>()));

using TestCalculatePointwiseToleranceBfp16
    = TestCalculatePointwiseTolerance<bfloat16, bfloat16, bfloat16>;
TEST_P(TestCalculatePointwiseToleranceBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceBfp16,
    ::testing::ValuesIn(
        getPointwiseToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()));

using TestCalculatePointwiseToleranceComputeFloatFp16
    = TestCalculatePointwiseTolerance<half, float, float>;
TEST_P(TestCalculatePointwiseToleranceComputeFloatFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceComputeFloatFp16,
    ::testing::ValuesIn(getPointwiseToleranceTestCases<TypeTriple<half, float, float>>()));

using TestCalculatePointwiseToleranceFp16 = TestCalculatePointwiseTolerance<half, half, half>;
TEST_P(TestCalculatePointwiseToleranceFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculatePointwiseToleranceFp16,
    ::testing::ValuesIn(getPointwiseToleranceTestCases<TypeTriple<half, half, half>>()));

// Bitwise must produce non-zero tolerance (epsilon floor prevents 0-tolerance fragility)
TEST(TestCalculatePointwiseTolerance, BitwiseHasNonZeroTolerance)
{
    // float/float/float: C=1 * 2^-23 * 1.0 > 0
    const auto tol
        = calculatePointwiseTolerance<float, float, float>(1.0, PointwiseErrorClass::BITWISE);
    EXPECT_GT(tol, 0.0f);

    // half/half/half: C=1 * 2^-10 * 1.0 > 0
    const auto tolHalf
        = calculatePointwiseTolerance<half, half, half>(1.0, PointwiseErrorClass::BITWISE);
    EXPECT_GT(tolHalf, 0.0f);

    // bfloat16/bfloat16/bfloat16: C=1 * 2^-7 * 1.0 > 0
    const auto tolBf16 = calculatePointwiseTolerance<bfloat16, bfloat16, bfloat16>(
        1.0, PointwiseErrorClass::BITWISE);
    EXPECT_GT(tolBf16, 0.0f);
}

// Test that tolerance scales linearly with scale
TEST(TestCalculatePointwiseTolerance, ScalesWithScale)
{
    const auto tol1
        = calculatePointwiseTolerance<float, float, float>(1.0, PointwiseErrorClass::LINEAR);
    const auto tol100
        = calculatePointwiseTolerance<float, float, float>(100.0, PointwiseErrorClass::LINEAR);

    EXPECT_NEAR(tol100 / tol1, 100.0f, 1e-3f);
}

// Test that C_low >= C_high for all error classes (invariant)
TEST(TestCalculatePointwiseTolerance, LowPrecisionMultiplierNotLessThanHigh)
{
    for(const auto errorClass : {PointwiseErrorClass::BITWISE,
                                 PointwiseErrorClass::LINEAR,
                                 PointwiseErrorClass::RATIONAL,
                                 PointwiseErrorClass::TRANSCENDENTAL_FWD,
                                 PointwiseErrorClass::TRANSCENDENTAL_BWD,
                                 PointwiseErrorClass::COMPOSITE_FWD,
                                 PointwiseErrorClass::COMPOSITE_BWD})
    {
        // Compare tolerance for low-precision compute vs high-precision compute,
        // both with same type for input/output to isolate the C multiplier.
        const auto tolHigh = calculatePointwiseTolerance<float, float, float>(1.0, errorClass);
        const auto tolLowBf16
            = calculatePointwiseTolerance<bfloat16, bfloat16, bfloat16>(1.0, errorClass);
        const auto tolLowHalf = calculatePointwiseTolerance<half, half, half>(1.0, errorClass);

        // Normalize by epsilon to extract C: tol = C * epsilon * inputScale
        // C_high = tolHigh / epsilon_float, C_low_bf16 = tolLowBf16 / epsilon_bf16
        const auto epsFloat = static_cast<double>(std::numeric_limits<float>::epsilon());
        const auto epsBf16 = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
        const auto epsHalf = static_cast<double>(std::numeric_limits<half>::epsilon());

        const double cHigh = static_cast<double>(tolHigh) / epsFloat;
        const double cLowBf16 = static_cast<double>(tolLowBf16) / epsBf16;
        const double cLowHalf = static_cast<double>(tolLowHalf) / epsHalf;

        EXPECT_GE(cLowBf16, cHigh)
            << "C_low(bf16) < C_high for class " << static_cast<int>(errorClass);
        EXPECT_GE(cLowHalf, cHigh)
            << "C_low(half) < C_high for class " << static_cast<int>(errorClass);
    }
}

// Test that calculatePointwiseTolerance detects wrong outputs
TEST(TestCalculatePointwiseTolerance, DetectsFailure)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1, 1, 1};

    const auto baseline = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualPassing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualFailing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);

    // For float/float/float, TRANSCENDENTAL_FWD, scale=1.0:
    // tol = 8 * 2^-23 ≈ 9.54e-7 (no cast errors, clean C * epsilon * scale)
    baseline->fillTensorWithValue(1.0f);
    actualPassing->fillTensorWithValue(1.0f + 1.0e-7f); // Error 1e-7 < 9.54e-7
    actualFailing->fillTensorWithValue(1.0f + 2.0e-6f); // Error 2e-6 > 9.54e-7

    const auto tol = calculatePointwiseTolerance<float, float, float>(
        1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD);

    const auto validator = hipdnn_test_sdk::utilities::createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, tol, 0);

    bool valid = validator->allClose(*baseline, *actualPassing);
    EXPECT_TRUE(valid);

    valid = validator->allClose(*baseline, *actualFailing);
    EXPECT_FALSE(valid);
}

// Test that backward ops always have higher tolerance than forward ops
TEST(TestCalculatePointwiseTolerance, BackwardToleranceExceedsForward)
{
    const auto transFwd = calculatePointwiseTolerance<float, float, float>(
        1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD);
    const auto transBwd = calculatePointwiseTolerance<float, float, float>(
        1.0, PointwiseErrorClass::TRANSCENDENTAL_BWD);
    EXPECT_GT(transBwd, transFwd);

    const auto compFwd
        = calculatePointwiseTolerance<float, float, float>(1.0, PointwiseErrorClass::COMPOSITE_FWD);
    const auto compBwd
        = calculatePointwiseTolerance<float, float, float>(1.0, PointwiseErrorClass::COMPOSITE_BWD);
    EXPECT_GT(compBwd, compFwd);

    // Same invariant for low precision
    const auto transFwdBf16 = calculatePointwiseTolerance<bfloat16, bfloat16, bfloat16>(
        1.0, PointwiseErrorClass::TRANSCENDENTAL_FWD);
    const auto transBwdBf16 = calculatePointwiseTolerance<bfloat16, bfloat16, bfloat16>(
        1.0, PointwiseErrorClass::TRANSCENDENTAL_BWD);
    EXPECT_GT(transBwdBf16, transFwdBf16);
}

// =================================================================================================
// TestClassifyPointwiseOp — exercises every PointwiseMode branch in classifyPointwiseOp
// and isBoundedOutput for code coverage.
// =================================================================================================

using hipdnn_flatbuffers_sdk::data_objects::EnumNamesPointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::EnumValuesPointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

// Verify one representative per error class for correctness
TEST(TestClassifyPointwiseOp, OnePerClassCorrect)
{
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::ABS), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::ADD), PointwiseErrorClass::LINEAR);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::DIV), PointwiseErrorClass::RATIONAL);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::EXP), PointwiseErrorClass::TRANSCENDENTAL_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::TANH_BWD),
              PointwiseErrorClass::TRANSCENDENTAL_BWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::GELU_FWD), PointwiseErrorClass::COMPOSITE_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::GELU_BWD), PointwiseErrorClass::COMPOSITE_BWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::IDENTITY), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::CEIL), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::CMP_EQ), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::CMP_LT), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::LOGICAL_OR), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::LOGICAL_NOT), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::GEN_INDEX), PointwiseErrorClass::BITWISE);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::ADD_SQUARE), PointwiseErrorClass::LINEAR);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::RSQRT), PointwiseErrorClass::RATIONAL);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::LOG), PointwiseErrorClass::TRANSCENDENTAL_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::TAN), PointwiseErrorClass::TRANSCENDENTAL_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::ERF), PointwiseErrorClass::TRANSCENDENTAL_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::ELU_BWD), PointwiseErrorClass::TRANSCENDENTAL_BWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::SOFTPLUS_FWD), PointwiseErrorClass::COMPOSITE_FWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::GELU_APPROX_TANH_BWD),
              PointwiseErrorClass::COMPOSITE_BWD);
    EXPECT_EQ(classifyPointwiseOp(PointwiseMode::SWISH_BWD), PointwiseErrorClass::COMPOSITE_BWD);

    // Tolerance increases with error class (bitwise < linear < rational < transcendental < composite)
    // Tolerance of backward modes exceed their forward counterparts
    const auto tolerance = [](PointwiseMode mode) {
        return calculatePointwiseTolerance<float, float, float>(1.0, classifyPointwiseOp(mode));
    };
    EXPECT_LT(tolerance(PointwiseMode::FLOOR), tolerance(PointwiseMode::ADD_SQUARE));
    EXPECT_LT(tolerance(PointwiseMode::ADD_SQUARE), tolerance(PointwiseMode::DIV));
    EXPECT_LT(tolerance(PointwiseMode::DIV), tolerance(PointwiseMode::EXP));
    EXPECT_LT(tolerance(PointwiseMode::EXP), tolerance(PointwiseMode::SOFTPLUS_FWD));
    EXPECT_GT(tolerance(PointwiseMode::ELU_BWD), tolerance(PointwiseMode::ELU_FWD));
    EXPECT_GT(tolerance(PointwiseMode::GELU_BWD), tolerance(PointwiseMode::GELU_FWD));
    EXPECT_GT(tolerance(PointwiseMode::GELU_APPROX_TANH_BWD),
              tolerance(PointwiseMode::GELU_APPROX_TANH_FWD));
    EXPECT_GT(tolerance(PointwiseMode::SWISH_BWD), tolerance(PointwiseMode::SWISH_FWD));
    EXPECT_GT(tolerance(PointwiseMode::SOFTPLUS_BWD), tolerance(PointwiseMode::SOFTPLUS_FWD));
}

// Exercise every enum value for branch coverage; verify result is a valid class
TEST(TestClassifyPointwiseOp, AllModesReturnValidClass)
{
    for(const auto mode : EnumValuesPointwiseMode())
    {
        if(mode == PointwiseMode::UNSET)
        {
            continue;
        }
        const auto errorClass = classifyPointwiseOp(mode);
        EXPECT_LE(static_cast<uint8_t>(errorClass),
                  static_cast<uint8_t>(PointwiseErrorClass::COMPOSITE_BWD))
            << "invalid class for " << EnumNamesPointwiseMode()[static_cast<int>(mode)];

        // Tolerances must be positive but small relative to the value scale for every mode
        const auto name = std::string(EnumNamesPointwiseMode()[static_cast<int>(mode)]);
        EXPECT_GT((calculatePointwiseTolerance<float, float, float>(1.0, errorClass)), 0.0f)
            << name;
        EXPECT_GT((calculatePointwiseTolerance<half, half, float>(1.0, errorClass)), 0.0f) << name;
        EXPECT_GT((calculatePointwiseTolerance<bfloat16, bfloat16, float>(1.0, errorClass)), 0.0f)
            << name;
        EXPECT_LT((calculatePointwiseTolerance<float, float, float>(1.0, errorClass)), 1e-4f)
            << name;
        EXPECT_LT((calculatePointwiseTolerance<half, half, float>(1.0, errorClass)), 0.05f) << name;
        EXPECT_LT((calculatePointwiseTolerance<bfloat16, bfloat16, float>(1.0, errorClass)), 0.05f)
            << name;
    }

    // The float evaluation of the unary modes that are not exact (EXP, LOG, SQRT, RSQRT, RECIPROCAL,
    // SIN, TAN, ERF, ELU_FWD, SOFTPLUS_FWD), run through the CPU reference with float compute, must
    // stay within the tolerance of their class relative to the exact (double) result. IDENTITY,
    // CEIL, FLOOR, LOGICAL_NOT and GEN_INDEX are exact and are not part of this table.
    struct UnaryCase
    {
        PointwiseMode mode;
        double input;
        double exact;
    };

    const std::vector<UnaryCase> allCases = {
        {PointwiseMode::EXP, 1.5, std::exp(1.5)},
        {PointwiseMode::LOG, 2.5, std::log(2.5)},
        {PointwiseMode::SQRT, 3.0, std::sqrt(3.0)},
        {PointwiseMode::RSQRT, 3.0, 1.0 / std::sqrt(3.0)},
        {PointwiseMode::RECIPROCAL, 3.0, 1.0 / 3.0},
        {PointwiseMode::SIN, 1.2, std::sin(1.2)},
        {PointwiseMode::TAN, 0.7, std::tan(0.7)},
        {PointwiseMode::ERF, 0.8, std::erf(0.8)},
        {PointwiseMode::ELU_FWD, -1.3, std::exp(-1.3) - 1.0},
        {PointwiseMode::SOFTPLUS_FWD, 0.9, std::log(1.0 + std::exp(0.9))},
    };

    for(const auto& testCase : allCases)
    {
        hipdnn_data_sdk::utilities::Tensor<float> input({1, 1, 1, 1});
        hipdnn_data_sdk::utilities::Tensor<float> output({1, 1, 1, 1});
        input.fillWithValue(static_cast<float>(testCase.input));

        hipdnn_test_sdk::utilities::ReferencePointwiseBase<
            hipdnn_test_sdk::utilities::CpuDeviceExecutor<float, float>,
            float,
            float,
            float>::pointwiseCompute<float>(testCase.mode, output, input);

        const double scale = isBoundedOutput(testCase.mode)
                                 ? 1.0
                                 : std::max(std::abs(testCase.input), std::abs(testCase.exact));
        const auto tol = static_cast<double>(calculatePointwiseTolerance<float, float, float>(
            scale, classifyPointwiseOp(testCase.mode)));

        EXPECT_LE(std::abs(static_cast<double>(output.getHostValue(0, 0, 0, 0)) - testCase.exact),
                  tol)
            << EnumNamesPointwiseMode()[static_cast<int>(testCase.mode)];
    }
}

// Only SIGMOID_FWD, TANH_FWD, ERF are bounded; all others are not
TEST(TestClassifyPointwiseOp, BoundedOutputCorrect)
{
    EXPECT_TRUE(isBoundedOutput(PointwiseMode::SIGMOID_FWD));
    EXPECT_TRUE(isBoundedOutput(PointwiseMode::TANH_FWD));
    EXPECT_TRUE(isBoundedOutput(PointwiseMode::ERF));

    for(const auto mode : EnumValuesPointwiseMode())
    {
        if(mode == PointwiseMode::UNSET || mode == PointwiseMode::SIGMOID_FWD
           || mode == PointwiseMode::TANH_FWD || mode == PointwiseMode::ERF)
        {
            continue;
        }
        EXPECT_FALSE(isBoundedOutput(mode))
            << EnumNamesPointwiseMode()[static_cast<int>(mode)] << " should not be bounded";
    }
}

// =================================================================================================
// PointwiseOutputToleranceFixture
// =================================================================================================

template <typename T>
class PointwiseOutputToleranceFixture : public ::testing::Test
{
};

using PointwiseOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(PointwiseOutputToleranceFixture, PointwiseOutputToleranceTypes, );

TYPED_TEST(PointwiseOutputToleranceFixture, BitwiseExactAndCast)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());

    const auto exactTol
        = calculatePointwiseOutputTolerance<T>(PointwiseErrorClass::BITWISE, 5.0, true);
    EXPECT_DOUBLE_EQ(exactTol.atol, 0.0);
    EXPECT_DOUBLE_EQ(exactTol.rtol, 0.0);

    const auto castTol
        = calculatePointwiseOutputTolerance<T>(PointwiseErrorClass::BITWISE, 5.0, false);
    EXPECT_DOUBLE_EQ(castTol.atol, minNormal);
    EXPECT_DOUBLE_EQ(castTol.rtol, 2.0 * eps);
}

TYPED_TEST(PointwiseOutputToleranceFixture, ArithmeticClassesClosedFormAndMonotonic)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    constexpr double OUTPUT_SCALE = 5.0;

    struct ClassExpectation
    {
        PointwiseErrorClass errorClass;
        double kC;
    };

    const std::vector<ClassExpectation> classes = {
        {PointwiseErrorClass::LINEAR, 4.0},
        {PointwiseErrorClass::RATIONAL, 8.0},
        {PointwiseErrorClass::TRANSCENDENTAL_FWD, 12.0},
        {PointwiseErrorClass::TRANSCENDENTAL_BWD, 16.0},
        {PointwiseErrorClass::COMPOSITE_FWD, 24.0},
        {PointwiseErrorClass::COMPOSITE_BWD, 32.0},
    };

    double prevRtol = -1.0;
    double prevAtol = -1.0;
    for(const auto& item : classes)
    {
        const auto tol = calculatePointwiseOutputTolerance<T>(item.errorClass, OUTPUT_SCALE, true);
        const double expectedRtol = 2.0 * eps + item.kC * u32;
        const double expectedAtol = item.kC * u32 * OUTPUT_SCALE + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
        EXPECT_GT(tol.rtol, prevRtol);
        EXPECT_GT(tol.atol, prevAtol);
        prevRtol = tol.rtol;
        prevAtol = tol.atol;
    }
}

TYPED_TEST(PointwiseOutputToleranceFixture, DoubleComputeAndLambdaAndOutputScale)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u53 = std::ldexp(1.0, -53);
    constexpr double OUTPUT_SCALE = 5.0;

    const auto floatCompute = calculatePointwiseOutputTolerance<T>(
        PointwiseErrorClass::RATIONAL, OUTPUT_SCALE, true, false);
    const auto doubleCompute = calculatePointwiseOutputTolerance<T>(
        PointwiseErrorClass::RATIONAL, OUTPUT_SCALE, true, true);
    EXPECT_NEAR(doubleCompute.rtol, 2.0 * eps + 8.0 * u53, 1e-15);
    EXPECT_NEAR(doubleCompute.atol, 8.0 * u53 * OUTPUT_SCALE + minNormal, 1e-12);
    EXPECT_LT(doubleCompute.rtol, floatCompute.rtol);
    EXPECT_LT(doubleCompute.atol, floatCompute.atol);

    PointwiseToleranceCoefficients coeffs;
    coeffs.lambda = 3.0;
    coeffs.lambdaPerQuarticRootK = 2.0;
    coeffs.lambdaMax = 4.0;
    const auto withLambda = calculatePointwiseOutputTolerance<T>(
        PointwiseErrorClass::RATIONAL, OUTPUT_SCALE, true, false, coeffs);
    EXPECT_NEAR(withLambda.atol - floatCompute.atol, 4.0 * eps * OUTPUT_SCALE, 1e-12);
    EXPECT_DOUBLE_EQ(withLambda.rtol, floatCompute.rtol);

    const auto doubledScale = calculatePointwiseOutputTolerance<T>(
        PointwiseErrorClass::RATIONAL, 2.0 * OUTPUT_SCALE, true, false);
    EXPECT_NEAR(doubledScale.atol - minNormal, 2.0 * (floatCompute.atol - minNormal), 1e-12);
    EXPECT_DOUBLE_EQ(doubledScale.rtol, floatCompute.rtol);
}

TYPED_TEST(PointwiseOutputToleranceFixture, InvalidInputsAndOverflowAreRejected)
{
    using T = TypeParam;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    for(const double badScale : {-1.0, nan, inf, -inf})
    {
        EXPECT_THROW(
            calculatePointwiseOutputTolerance<T>(PointwiseErrorClass::LINEAR, badScale, true),
            std::invalid_argument);
    }

    EXPECT_THROW(
        calculatePointwiseOutputTolerance<T>(static_cast<PointwiseErrorClass>(255), 1.0, true),
        std::invalid_argument);

    PointwiseToleranceCoefficients perKAlone;
    perKAlone.lambdaPerQuarticRootK = 1.0;
    EXPECT_THROW(calculatePointwiseOutputTolerance<T>(
                     PointwiseErrorClass::LINEAR, 1.0, true, false, perKAlone),
                 std::invalid_argument);

    PointwiseToleranceCoefficients badLambda;
    badLambda.lambda = -1.0;
    EXPECT_THROW(calculatePointwiseOutputTolerance<T>(
                     PointwiseErrorClass::LINEAR, 1.0, true, false, badLambda),
                 std::invalid_argument);

    EXPECT_THROW(calculatePointwiseOutputTolerance<T>(PointwiseErrorClass::LINEAR, 1e100, true),
                 std::overflow_error);

    PointwiseToleranceCoefficients hugeLambda;
    hugeLambda.lambda = 1e308;
    hugeLambda.lambdaPerQuarticRootK = 1e308;
    EXPECT_THROW(calculatePointwiseOutputTolerance<T>(
                     PointwiseErrorClass::LINEAR, 0.0, true, false, hugeLambda),
                 std::overflow_error);
}
