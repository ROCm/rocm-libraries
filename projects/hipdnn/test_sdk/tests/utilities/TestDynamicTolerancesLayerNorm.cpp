// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesLayerNorm.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace hipdnn_test_sdk::utilities::layernorm;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::half;
using hipdnn_test_sdk::utilities::computeGamma;

template <typename Out, typename In, typename Comp>
struct TypeTriple
{
    using OutputType = Out;
    using InputType = In;
    using ComputeType = Comp;
};

// =================================================================================================
// TestCalculateLayernormFpropTolerance
// =================================================================================================

struct LayernormFpropToleranceTestCase
{
    double xMin;
    double xMax;
    double scaleMin;
    double scaleMax;
    int64_t normalizedElementCount;
    double biasMin;
    double biasMax;
    double expectedTolerance;
    bool expectThrow = false;

    friend std::ostream& operator<<(std::ostream& os, const LayernormFpropToleranceTestCase& tc)
    {
        os << "xMin: " << tc.xMin << ", xMax: " << tc.xMax << ", scaleMin: " << tc.scaleMin
           << ", scaleMax: " << tc.scaleMax
           << ", normalizedElementCount: " << tc.normalizedElementCount
           << ", biasMin: " << tc.biasMin << ", biasMax: " << tc.biasMax
           << ", expectedTolerance: " << tc.expectedTolerance
           << ", expectThrow: " << (tc.expectThrow ? "true" : "false");
        return os;
    }
};

template <typename T>
std::vector<LayernormFpropToleranceTestCase> getLayernormFpropToleranceTestCases();

// LayerNorm tolerance has two error paths:
//   Path A (variance): gammaVar(2M)/2 * maxAbsScale  (sumAbsProductBound cancels)
//   Path B (mean):     gammaMean(M) * maxAbsScale
//   + NONLINEAR_OPS * u * maxAbsScale + maxAbsBias * u
// Combined: (gammaVar(2M)/2 + gammaMean(M) + 5u) * maxAbsScale + maxAbsBias * u

// Float / Float / Float
// For FP32 at small M, computeGamma uses linear bound: nU/(1-nU)
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<float, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {// normalizedElementCount = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // M=1, x=[-1,1], scale=[-1,1], no bias
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gammaVar(1) / 2.0) + gammaMean(1) + 5.0 * u},
            // M=10, x=[-1,1], scale=[-1,1], no bias
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u},
            // M=10, x=[-1000,1000], scale=[-1000,1000], no bias
            {-1000.0,
             1000.0,
             -1000.0,
             1000.0,
             10,
             0.0,
             0.0,
             ((gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u) * 1000.0},
            // M=3, x=[-1,1], scale=[-1,1], bias=[-0.5,0.5]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             3,
             -0.5,
             0.5,
             (gammaVar(3) / 2.0) + gammaMean(3) + 5.0 * u + 0.5 * u}};
}

// Float / Double / Float (Input casting error: inputEpsilon(double) < epsilon(float))
// Variance path accTol = gammaVar * S + S * epsilon → (gammaVar + u)/2 after propagation
// Mean path unaffected by input casting (absorbed by NONLINEAR_OPS)
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<float, double, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {
        // normalizedElementCount = 0 => throws
        {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
        // M=1
        {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, ((gammaVar(1) + u) / 2.0) + gammaMean(1) + 5.0 * u},
        // M=10
        {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, ((gammaVar(10) + u) / 2.0) + gammaMean(10) + 5.0 * u},
        // Zero input: x=0, range=0, all terms vanish
        {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Half / Float / Float (Output casting error: outputEpsilon(half=2^-10) > epsilon(float=2^-23))
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<half, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uHalf = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {// normalizedElementCount = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // M=1
            {-1.0,
             1.0,
             -1.0,
             1.0,
             1,
             0.0,
             0.0,
             (gammaVar(1) / 2.0) + gammaMean(1) + 5.0 * u + 1.0 * uHalf},
            // M=10
            {-1.0,
             1.0,
             -1.0,
             1.0,
             10,
             0.0,
             0.0,
             (gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u + 1.0 * uHalf},
            // Zero input: range=0, output cast term from maxOutputMagnitude=0 vanishes
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Half / Half / Half
// computeGamma selects linear vs statistical based on nU threshold (0.01).
// half epsilon = 2^-10.  Variance path: 2*M=2 -> nU=0.0039<0.01 (linear).
//                        Mean path:     M=1   -> nU=0.002<0.01 (linear).
// At M=10: variance 2*M=20 -> nU=0.039>=0.01 (statistical).
//          mean     M=10   -> nU=0.020>=0.01 (statistical).
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<half, half, half>>()
{
    auto u = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {// normalizedElementCount = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // M=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gammaVar(1) / 2.0) + gammaMean(1) + 5.0 * u},
            // M=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u},
            // Zero input: all terms vanish
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Bfloat16 / Float / Float (Output casting error: outputEpsilon(bf16=2^-7) > epsilon(float=2^-23))
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<bfloat16, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uBf16 = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {// normalizedElementCount = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // M=1
            {-1.0,
             1.0,
             -1.0,
             1.0,
             1,
             0.0,
             0.0,
             (gammaVar(1) / 2.0) + gammaMean(1) + 5.0 * u + 1.0 * uBf16},
            // M=10
            {-1.0,
             1.0,
             -1.0,
             1.0,
             10,
             0.0,
             0.0,
             (gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u + 1.0 * uBf16},
            // Zero input: range=0, output cast from maxOutputMagnitude=0 vanishes
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Bfloat16 / Bfloat16 / Bfloat16
// bf16 epsilon = 2^-7.  Variance: 2*M=2 -> nU=2*2*2^-7=0.03125>=0.01 -> statistical.
//                       Mean:     M=1   -> nU=2*1*2^-7=0.01563>=0.01 -> statistical.
template <>
std::vector<LayernormFpropToleranceTestCase>
    getLayernormFpropToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()
{
    auto u = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const auto gammaVar = [&](int64_t m) {
        return computeGamma(static_cast<uint64_t>(2) * static_cast<uint64_t>(m), u);
    };
    const auto gammaMean = [&](int64_t m) { return computeGamma(static_cast<uint64_t>(m), u); };
    return {// normalizedElementCount = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // M=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gammaVar(1) / 2.0) + gammaMean(1) + 5.0 * u},
            // M=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gammaVar(10) / 2.0) + gammaMean(10) + 5.0 * u},
            // Zero input: all terms vanish
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

template <typename Out, typename In, typename Comp>
class TestCalculateLayernormFpropTolerance
    : public ::testing::TestWithParam<LayernormFpropToleranceTestCase>
{
protected:
    void verifyTolerance()
    {
        const auto& params = GetParam();

        if(params.expectThrow)
        {
            EXPECT_THROW(
                (calculateLayernormFpropTolerance<Out, In, Comp>(params.xMin,
                                                                 params.xMax,
                                                                 params.scaleMin,
                                                                 params.scaleMax,
                                                                 params.normalizedElementCount,
                                                                 params.biasMin,
                                                                 params.biasMax)),
                std::invalid_argument);
        }
        else
        {
            const auto tol
                = calculateLayernormFpropTolerance<Out, In, Comp>(params.xMin,
                                                                  params.xMax,
                                                                  params.scaleMin,
                                                                  params.scaleMax,
                                                                  params.normalizedElementCount,
                                                                  params.biasMin,
                                                                  params.biasMax);

            const auto expected = static_cast<float>(params.expectedTolerance);

            EXPECT_NEAR(
                tol, expected, std::max(expected * 0.01f, std::numeric_limits<float>::min()));
        }
    }
};

using TestCalculateLayernormFpropToleranceFp32
    = TestCalculateLayernormFpropTolerance<float, float, float>;
TEST_P(TestCalculateLayernormFpropToleranceFp32, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceFp32,
    ::testing::ValuesIn(getLayernormFpropToleranceTestCases<TypeTriple<float, float, float>>()));

using TestCalculateLayernormFpropToleranceInputDouble
    = TestCalculateLayernormFpropTolerance<float, double, float>;
TEST_P(TestCalculateLayernormFpropToleranceInputDouble, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceInputDouble,
    ::testing::ValuesIn(getLayernormFpropToleranceTestCases<TypeTriple<float, double, float>>()));

using TestCalculateLayernormFpropToleranceComputeFloatFp16
    = TestCalculateLayernormFpropTolerance<half, float, float>;
TEST_P(TestCalculateLayernormFpropToleranceComputeFloatFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceComputeFloatFp16,
    ::testing::ValuesIn(getLayernormFpropToleranceTestCases<TypeTriple<half, float, float>>()));

using TestCalculateLayernormFpropToleranceFp16
    = TestCalculateLayernormFpropTolerance<half, half, half>;
TEST_P(TestCalculateLayernormFpropToleranceFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceFp16,
    ::testing::ValuesIn(getLayernormFpropToleranceTestCases<TypeTriple<half, half, half>>()));

using TestCalculateLayernormFpropToleranceComputeFloatBfp16
    = TestCalculateLayernormFpropTolerance<bfloat16, float, float>;
TEST_P(TestCalculateLayernormFpropToleranceComputeFloatBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceComputeFloatBfp16,
    ::testing::ValuesIn(getLayernormFpropToleranceTestCases<TypeTriple<bfloat16, float, float>>()));

using TestCalculateLayernormFpropToleranceBfp16
    = TestCalculateLayernormFpropTolerance<bfloat16, bfloat16, bfloat16>;
TEST_P(TestCalculateLayernormFpropToleranceBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateLayernormFpropToleranceBfp16,
    ::testing::ValuesIn(
        getLayernormFpropToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()));

// Test that calculateLayernormFpropTolerance catches simulated wrong outputs
TEST(TestCalculateLayernormFpropTolerance, DetectsFailure)
{
    // M=100, x=[-1,1], scale=[-1,1]
    const std::vector<int64_t> dims = {1, 1, 10, 10};
    const std::vector<int64_t> strides = {100, 100, 10, 1};

    const auto baseline = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualPassing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualFailing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);

    baseline->fillTensorWithValue(1.0f);
    actualPassing->fillTensorWithValue(1.000001f); // Small error
    actualFailing->fillTensorWithValue(1.2f); // Large error

    const auto tol
        = calculateLayernormFpropTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 100);

    // For FP32, M=100 (2M=200 accum): tolerance should be small
    EXPECT_LT(tol, 0.01f);
    EXPECT_GT(tol, 1e-6f);

    const auto validator = hipdnn_test_sdk::utilities::createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, tol, 0);

    bool valid = validator->allClose(*baseline, *actualPassing);
    EXPECT_TRUE(valid);

    valid = validator->allClose(*baseline, *actualFailing);
    EXPECT_FALSE(valid);
}

// Test that calculateLayernormFpropTolerance throws when gamma >= 0.5
TEST(TestCalculateLayernormFpropTolerance, ThrowsOnSingularity)
{
    // For float, epsilon = 2^-23 ~ 1.19e-7.
    // computeGamma uses 2M accumulations. Statistical bound: gamma = 6*sqrt(2*2M)*u
    // gamma >= 0.5 -> 2M >= (0.5/(6*u))^2 / 2 -> M >= (0.5/(6*u))^2 / 4
    // M >= (0.5/(6*1.19e-7))^2/4 ~ 1.47e11. Use 1.5e11.
    EXPECT_THROW((calculateLayernormFpropTolerance<float, float, float>(
                     -1.0, 1.0, -1.0, 1.0, 150000000000LL)),
                 std::overflow_error);

    // For bfloat16, epsilon = 2^-7. gamma >= 0.5 at much smaller M.
    // gamma = 6*sqrt(2*2M)*u >= 0.5 -> M >= (0.5/(6*2^-7))^2/4 ~ 17.1. Use M=50.
    EXPECT_THROW(
        (calculateLayernormFpropTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 50)),
        std::overflow_error);

    // For half, epsilon = 2^-10. gamma >= 0.5 -> M >= (0.5/(6*2^-10))^2/4 ~ 1093. Use M=2500.
    EXPECT_THROW((calculateLayernormFpropTolerance<half, half, half>(-1.0, 1.0, -1.0, 1.0, 2500)),
                 std::overflow_error);

    // float/double/float uses float epsilon -> same threshold as float/float/float
    EXPECT_THROW((calculateLayernormFpropTolerance<float, double, float>(
                     -1.0, 1.0, -1.0, 1.0, 150000000000LL)),
                 std::overflow_error);
}

// Test that calculateLayernormFpropTolerance throws when tolerance exceeds OutputType max
TEST(TestCalculateLayernormFpropTolerance, ThrowsOnOutputOverflow)
{
    // OutputType = half (max approx 65504)
    // Use very large scale to push tolerance above half max.
    // M=10, x=[-1,1], scale=[-1e8,1e8]
    // output cast term: maxAbsScale * uHalf = 1e8 * 2^-10 ~ 97656 >> 65504
    EXPECT_THROW((calculateLayernormFpropTolerance<half, float, float>(-1.0, 1.0, -1e8, 1e8, 10)),
                 std::overflow_error);

    // half/half/half with very large scale
    EXPECT_THROW((calculateLayernormFpropTolerance<half, half, half>(-1000, 1000, -1e7, 1e7, 10)),
                 std::overflow_error);
}

// Test zero input (x=0) produces a valid small tolerance
TEST(TestCalculateLayernormFpropTolerance, ZeroInput)
{
    // When x=0, range=0, all accumulation and mean path terms vanish.
    // propagatedTolerance = maxAbsBias * epsilon
    const auto tol = calculateLayernormFpropTolerance<float, float, float>(0.0, 0.0, -1.0, 1.0, 10);
    EXPECT_EQ(tol, 0.0f);

    // With bias (float)
    const auto tolBias
        = calculateLayernormFpropTolerance<float, float, float>(0.0, 0.0, -1.0, 1.0, 10, -0.5, 0.5);
    EXPECT_GT(tolBias, 0.0f);

    // Zero input with bfloat16 output casting: outputEpsilon(bf16) > epsilon(float), but
    // maxOutputMagnitude=0, so output cast term also vanishes
    const auto tolBf16
        = calculateLayernormFpropTolerance<bfloat16, float, float>(0.0, 0.0, -1.0, 1.0, 10);
    EXPECT_EQ(tolBf16, 0.0f);

    // Zero input with bias and half output: bias term + output cast of bias
    const auto uFloat = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uHalf = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto tolHalfBias
        = calculateLayernormFpropTolerance<half, float, float>(0.0, 0.0, -1.0, 1.0, 10, -0.5, 0.5);
    // Expected: maxAbsBias * epsilon + maxOutputMagnitude * outputEpsilon
    //         = 0.5 * uFloat + 0.5 * uHalf
    const auto expectedHalfBias = static_cast<float>(0.5 * uFloat + 0.5 * uHalf);
    EXPECT_NEAR(tolHalfBias, expectedHalfBias, 1e-10f);
}

// Sanity check: tolerance scaling behavior with increasing M.
// For small M with FP32, computeGamma uses linear bound -> dominant term ~ 2M * u
// For BF16, computeGamma uses statistical bound -> dominant term ~ sqrt(2M) * u
TEST(TestCalculateLayernormFpropTolerance, ToleranceScalesWithM)
{
    // FP32: tolerance should grow roughly linearly with M (gamma/2 ~ M*u)
    const auto tolFp32M1
        = calculateLayernormFpropTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 1);
    const auto tolFp32M10
        = calculateLayernormFpropTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 10);
    const auto tolFp32M100
        = calculateLayernormFpropTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 100);

    EXPECT_LT(tolFp32M1, tolFp32M10) << "FP32: M=10 should have higher tolerance than M=1";
    EXPECT_LT(tolFp32M10, tolFp32M100) << "FP32: M=100 should have higher tolerance than M=10";

    // Ratio check: M=100 vs M=1 (use wide spread so gamma term dominates the constant 5u)
    const auto ratioFp32 = static_cast<double>(tolFp32M100) / static_cast<double>(tolFp32M1);
    EXPECT_GT(ratioFp32, 10.0) << "FP32: ratio M100/M1 should reflect ~M growth";

    // BF16 (statistical): tolerance should grow ~ sqrt(M)
    // M=50 with 2*50=100 accum: gamma ~ 6*sqrt(200)*2^-7 ~ 0.663 >= 0.5, so use M=25 as upper
    const auto tolBf16M1
        = calculateLayernormFpropTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 1);
    const auto tolBf16M5
        = calculateLayernormFpropTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 5);
    const auto tolBf16M25
        = calculateLayernormFpropTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 25);

    EXPECT_LT(tolBf16M1, tolBf16M5) << "BF16: M=5 should have higher tolerance than M=1";
    EXPECT_LT(tolBf16M5, tolBf16M25) << "BF16: M=25 should have higher tolerance than M=5";

    const auto ratioBf16 = static_cast<double>(tolBf16M5) / static_cast<double>(tolBf16M1);
    EXPECT_GT(ratioBf16, 1.5) << "BF16: ratio M5/M1 should reflect sqrt(M) growth";
}

// =================================================================================================
// TestLayernormOutputTolerance
// =================================================================================================

using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::RoundingPoint;

template <typename T>
class TestLayernormOutputTolerance : public ::testing::Test
{
};

using LayernormOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(TestLayernormOutputTolerance, LayernormOutputToleranceTypes, );

TYPED_TEST(TestLayernormOutputTolerance, ForwardClosedFormExactForAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double cAccum = DEFAULT_FLOAT_SUMMATION_ORDER;

    // Uniform [0, 2]: mean = 1.0, var = 1/3, rms = sqrt(4/3)
    LayernormFwdToleranceParams baseParams;
    baseParams.normalizedSize = 64;
    baseParams.rmsX = std::sqrt(4.0 / 3.0);
    baseParams.varX = 1.0 / 3.0;
    baseParams.rmsScale = 1.25;
    baseParams.rmsBias = 0.5;
    baseParams.epsilonLn = 1e-5;
    baseParams.outputScale = 1.5;

    const double sqrtM = 8.0;
    const double sk = sqrtM * u32;
    const double kappa = std::sqrt((4.0 / 3.0) / (1.0 / 3.0 + 1e-5));
    const double invVarTyp = 1.0 / std::sqrt(1.0 / 3.0 + 1e-5);
    const double sigY = (baseParams.rmsScale + baseParams.rmsBias) * baseParams.outputScale;

    {
        auto pMean = baseParams;
        pMean.kind = LayernormOutputKind::MEAN;
        const auto tol = calculateLayernormFwdOutputTolerance<T>(pMean);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * sk + 2.0 * u32;
        }
        const double expectedAtol = cAccum * sk * (baseParams.rmsX / sqrtM) + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto pInvVar = baseParams;
        pInvVar.kind = LayernormOutputKind::INV_VARIANCE;
        const auto tol = calculateLayernormFwdOutputTolerance<T>(pInvVar);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * sk * kappa + 4.0 * u32;
        }
        const double expectedAtol = (cAccum * sk * kappa + 4.0 * u32) * invVarTyp + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto pY = baseParams;
        pY.kind = LayernormOutputKind::Y;
        const auto tol = calculateLayernormFwdOutputTolerance<T>(pY);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * sk * kappa + 6.0 * u32;
        }
        const double expectedAtol
            = cAccum * sk * kappa * baseParams.rmsScale * baseParams.outputScale + 6.0 * u32 * sigY
              + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }
}

TYPED_TEST(TestLayernormOutputTolerance, BackwardClosedFormExactForAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double cAccum = DEFAULT_FLOAT_SUMMATION_ORDER;

    LayernormBwdToleranceParams baseParams;
    baseParams.normalizedSize = 64;
    baseParams.outerSize = 144;
    baseParams.rmsDy = std::sqrt(4.0 / 3.0);
    baseParams.rmsScale = 1.25;
    baseParams.rmsInvVar = std::sqrt(3.0);
    baseParams.rmsXhat = 1.1;

    const double sqrtM = 8.0;
    const double sqrtO = 12.0;
    const double skM = sqrtM * u32;
    const double skO = sqrtO * u32;

    {
        auto pDbias = baseParams;
        pDbias.kind = LayernormOutputKind::DBIAS;
        const auto tol = calculateLayernormBwdOutputTolerance<T>(pDbias);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skO;
        }
        const double expectedAtol = cAccum * skO * (sqrtO * baseParams.rmsDy) + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        // DBIAS uses outerSize, independent of normalizedSize
        pDbias.normalizedSize = 4096;
        const auto tolDiffM = calculateLayernormBwdOutputTolerance<T>(pDbias);
        EXPECT_DOUBLE_EQ(tolDiffM.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffM.rtol, tol.rtol);
    }

    {
        auto pDscale = baseParams;
        pDscale.kind = LayernormOutputKind::DSCALE;
        const auto tol = calculateLayernormBwdOutputTolerance<T>(pDscale);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skO;
        }
        const double expectedAtol
            = cAccum * skO * (sqrtO * baseParams.rmsXhat * baseParams.rmsDy) + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        // DSCALE uses outerSize, independent of normalizedSize
        pDscale.normalizedSize = 4096;
        const auto tolDiffM = calculateLayernormBwdOutputTolerance<T>(pDscale);
        EXPECT_DOUBLE_EQ(tolDiffM.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffM.rtol, tol.rtol);
    }

    {
        auto pDx = baseParams;
        pDx.kind = LayernormOutputKind::DX;
        const auto tol = calculateLayernormBwdOutputTolerance<T>(pDx);
        const double sigDx = baseParams.rmsScale * baseParams.rmsInvVar * baseParams.rmsDy
                             * (1.0 + baseParams.rmsXhat);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skM + 6.0 * u32;
        }
        const double expectedAtol = (cAccum * skM + 6.0 * u32) * sigDx + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        // DX uses normalizedSize, independent of outerSize
        pDx.outerSize = 4096;
        const auto tolDiffO = calculateLayernormBwdOutputTolerance<T>(pDx);
        EXPECT_DOUBLE_EQ(tolDiffO.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffO.rtol, tol.rtol);
    }
}

TYPED_TEST(TestLayernormOutputTolerance, ConditioningKappaAmplifiesForwardInvVarianceAndOutput)
{
    using T = TypeParam;
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);

    LayernormFwdToleranceParams wellConditioned;
    wellConditioned.normalizedSize = 64;
    wellConditioned.rmsX = std::sqrt(1.0 / 3.0);
    wellConditioned.varX = 1.0 / 3.0;
    wellConditioned.rmsScale = 1.0;
    wellConditioned.epsilonLn = 1e-5;

    auto illConditioned = wellConditioned;
    illConditioned.rmsX = std::sqrt(1e6 + 1.0 / 3.0);

    const double kappaWell = std::sqrt((1.0 / 3.0) / (1.0 / 3.0 + 1e-5));
    const double kappaIll = std::sqrt((1e6 + 1.0 / 3.0) / (1.0 / 3.0 + 1e-5));
    const double invVarTyp = 1.0 / std::sqrt(1.0 / 3.0 + 1e-5);
    const double sk = 8.0 * u32;

    wellConditioned.kind = LayernormOutputKind::INV_VARIANCE;
    illConditioned.kind = LayernormOutputKind::INV_VARIANCE;
    const auto tolInvWell = calculateLayernormFwdOutputTolerance<T>(wellConditioned);
    const auto tolInvIll = calculateLayernormFwdOutputTolerance<T>(illConditioned);
    EXPECT_GT(tolInvIll.atol, tolInvWell.atol * 100.0);
    EXPECT_NEAR((tolInvIll.atol - minNormal - 4.0 * u32 * invVarTyp)
                    / (tolInvWell.atol - minNormal - 4.0 * u32 * invVarTyp),
                kappaIll / kappaWell,
                1e-9);

    wellConditioned.kind = LayernormOutputKind::Y;
    illConditioned.kind = LayernormOutputKind::Y;
    const auto tolYWell = calculateLayernormFwdOutputTolerance<T>(wellConditioned);
    const auto tolYIll = calculateLayernormFwdOutputTolerance<T>(illConditioned);
    EXPECT_GT(tolYIll.atol, tolYWell.atol * 100.0);
    EXPECT_NEAR(tolYIll.atol - tolYWell.atol,
                DEFAULT_FLOAT_SUMMATION_ORDER * sk * (kappaIll - kappaWell),
                1e-12);
}

TYPED_TEST(TestLayernormOutputTolerance, ComputeInDoubleTightensForwardAndBackward)
{
    using T = TypeParam;

    {
        LayernormFwdToleranceParams fwdFloat;
        fwdFloat.normalizedSize = 64;
        fwdFloat.rmsX = std::sqrt(4.0 / 3.0);
        fwdFloat.varX = 1.0 / 3.0;
        fwdFloat.rmsScale = 1.5;
        fwdFloat.rmsBias = 0.5;
        auto fwdDouble = fwdFloat;
        fwdDouble.computeInDouble = true;

        for(const auto kind :
            {LayernormOutputKind::Y, LayernormOutputKind::MEAN, LayernormOutputKind::INV_VARIANCE})
        {
            fwdFloat.kind = kind;
            fwdDouble.kind = kind;
            const auto tolF = calculateLayernormFwdOutputTolerance<T>(fwdFloat);
            const auto tolD = calculateLayernormFwdOutputTolerance<T>(fwdDouble);
            EXPECT_LT(tolD.atol, tolF.atol);
            if constexpr(std::is_same_v<T, float>)
            {
                EXPECT_LT(tolD.rtol, tolF.rtol);
            }
            else
            {
                EXPECT_DOUBLE_EQ(tolD.rtol, tolF.rtol);
            }
        }
    }

    {
        LayernormBwdToleranceParams bwdFloat;
        bwdFloat.normalizedSize = 64;
        bwdFloat.outerSize = 64;
        bwdFloat.rmsDy = std::sqrt(4.0 / 3.0);
        bwdFloat.rmsScale = 1.5;
        bwdFloat.rmsInvVar = std::sqrt(3.0);
        bwdFloat.rmsXhat = 1.1;
        auto bwdDouble = bwdFloat;
        bwdDouble.computeInDouble = true;

        for(const auto kind :
            {LayernormOutputKind::DX, LayernormOutputKind::DSCALE, LayernormOutputKind::DBIAS})
        {
            bwdFloat.kind = kind;
            bwdDouble.kind = kind;
            const auto tolF = calculateLayernormBwdOutputTolerance<T>(bwdFloat);
            const auto tolD = calculateLayernormBwdOutputTolerance<T>(bwdDouble);
            EXPECT_LT(tolD.atol, tolF.atol);
            if constexpr(std::is_same_v<T, float>)
            {
                EXPECT_LT(tolD.rtol, tolF.rtol);
            }
            else
            {
                EXPECT_DOUBLE_EQ(tolD.rtol, tolF.rtol);
            }
        }
    }
}

TYPED_TEST(TestLayernormOutputTolerance, OutputScaleAndRoundingPointsPriceAdditively)
{
    using T = TypeParam;
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double bf16Eps = std::ldexp(1.0, -7);
    const double halfEps = std::ldexp(1.0, -10);
    const std::vector<RoundingPoint> points = {{bf16Eps, 2.0, 1.5}, {halfEps, 1.0, 0.5}};
    const double expectedPointDelta = 1.5 * bf16Eps * 2.0 + 0.5 * halfEps * 1.0;

    {
        LayernormFwdToleranceParams fwdParams;
        fwdParams.kind = LayernormOutputKind::Y;
        fwdParams.normalizedSize = 64;
        fwdParams.rmsX = std::sqrt(4.0 / 3.0);
        fwdParams.varX = 1.0 / 3.0;
        fwdParams.rmsScale = 1.5;
        fwdParams.rmsBias = 0.5;
        fwdParams.outputScale = 1.0;
        const auto scale1 = calculateLayernormFwdOutputTolerance<T>(fwdParams);
        fwdParams.outputScale = 2.5;
        const auto scale25 = calculateLayernormFwdOutputTolerance<T>(fwdParams);
        EXPECT_NEAR((scale25.atol - minNormal) / (scale1.atol - minNormal), 2.5, 1e-12);

        fwdParams.roundingPoints = points;
        const auto withPoints = calculateLayernormFwdOutputTolerance<T>(fwdParams);
        EXPECT_NEAR(withPoints.atol - scale25.atol, expectedPointDelta, 1e-12);
        EXPECT_DOUBLE_EQ(withPoints.rtol, scale25.rtol);
    }

    {
        LayernormBwdToleranceParams bwdParams;
        bwdParams.normalizedSize = 64;
        bwdParams.outerSize = 64;
        bwdParams.rmsDy = std::sqrt(4.0 / 3.0);
        bwdParams.rmsScale = 1.5;
        bwdParams.rmsInvVar = std::sqrt(3.0);
        bwdParams.rmsXhat = 1.1;

        for(const auto kind :
            {LayernormOutputKind::DX, LayernormOutputKind::DSCALE, LayernormOutputKind::DBIAS})
        {
            bwdParams.kind = kind;
            bwdParams.roundingPoints.clear();
            const auto without = calculateLayernormBwdOutputTolerance<T>(bwdParams);
            bwdParams.roundingPoints = points;
            const auto with = calculateLayernormBwdOutputTolerance<T>(bwdParams);
            EXPECT_NEAR(with.atol - without.atol, expectedPointDelta, 1e-12);
            EXPECT_DOUBLE_EQ(with.rtol, without.rtol);
        }
    }
}

TYPED_TEST(TestLayernormOutputTolerance, EngineCoefficientsAdjustAccumulationAndLambda)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());

    LayernormToleranceCoefficients sumCoeffs;
    sumCoeffs.summationOrder = 8.0;

    LayernormToleranceCoefficients lamCoeffs;
    lamCoeffs.lambda = 2.0;
    lamCoeffs.lambdaPerQuarticRootK = 3.0;
    lamCoeffs.lambdaMax = 9.0;

    {
        LayernormFwdToleranceParams fwdParams;
        fwdParams.normalizedSize = 16;
        fwdParams.rmsX = std::sqrt(4.0 / 3.0);
        fwdParams.varX = 1.0 / 3.0;
        fwdParams.rmsScale = 1.25;
        fwdParams.rmsBias = 0.5;

        for(const auto kind :
            {LayernormOutputKind::Y, LayernormOutputKind::MEAN, LayernormOutputKind::INV_VARIANCE})
        {
            fwdParams.kind = kind;
            const auto base = calculateLayernormFwdOutputTolerance<T>(fwdParams);
            const auto sumWider = calculateLayernormFwdOutputTolerance<T>(fwdParams, sumCoeffs);
            const auto lamWider = calculateLayernormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
            EXPECT_GT(sumWider.atol, base.atol);
            EXPECT_GT(lamWider.atol, base.atol);
            EXPECT_DOUBLE_EQ(lamWider.rtol, base.rtol);
            if constexpr(std::is_same_v<T, float>)
            {
                EXPECT_GT(sumWider.rtol, base.rtol);
            }
            else
            {
                EXPECT_DOUBLE_EQ(sumWider.rtol, base.rtol);
            }
        }

        fwdParams.kind = LayernormOutputKind::Y;
        const double sigY = (fwdParams.rmsScale + fwdParams.rmsBias) * fwdParams.outputScale;
        fwdParams.normalizedSize = 16;
        const auto base16 = calculateLayernormFwdOutputTolerance<T>(fwdParams);
        const auto lam16 = calculateLayernormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
        EXPECT_NEAR(lam16.atol - base16.atol, 8.0 * eps * sigY, 1e-12);

        fwdParams.normalizedSize = 256;
        const auto base256 = calculateLayernormFwdOutputTolerance<T>(fwdParams);
        const auto lam256 = calculateLayernormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
        EXPECT_NEAR(lam256.atol - base256.atol, 9.0 * eps * sigY, 1e-12);
    }

    {
        LayernormBwdToleranceParams bwdParams;
        bwdParams.normalizedSize = 16;
        bwdParams.outerSize = 256;
        bwdParams.rmsDy = std::sqrt(4.0 / 3.0);
        bwdParams.rmsScale = 1.25;
        bwdParams.rmsInvVar = std::sqrt(3.0);
        bwdParams.rmsXhat = 1.1;

        // DX uses normalizedSize=16 -> lambda=8; DBIAS/DSCALE use outerSize=256 -> capped lambda=9
        bwdParams.kind = LayernormOutputKind::DX;
        const double sigDx = bwdParams.rmsScale * bwdParams.rmsInvVar * bwdParams.rmsDy
                             * (1.0 + bwdParams.rmsXhat);
        const auto baseDx = calculateLayernormBwdOutputTolerance<T>(bwdParams);
        const auto lamDx = calculateLayernormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDx.atol - baseDx.atol, 8.0 * eps * sigDx, 1e-12);

        bwdParams.kind = LayernormOutputKind::DBIAS;
        const double sDbias = std::sqrt(256.0) * bwdParams.rmsDy;
        const auto baseDbias = calculateLayernormBwdOutputTolerance<T>(bwdParams);
        const auto lamDbias = calculateLayernormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDbias.atol - baseDbias.atol, 9.0 * eps * sDbias, 1e-12);

        bwdParams.kind = LayernormOutputKind::DSCALE;
        const double sDscale = std::sqrt(256.0) * bwdParams.rmsXhat * bwdParams.rmsDy;
        const auto baseDscale = calculateLayernormBwdOutputTolerance<T>(bwdParams);
        const auto lamDscale = calculateLayernormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDscale.atol - baseDscale.atol, 9.0 * eps * sDscale, 1e-12);
    }
}

// =================================================================================================
// TestLayernormOutputToleranceValidation
// =================================================================================================

TEST(TestLayernormOutputToleranceValidation, RejectsInvalidForwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        LayernormFwdToleranceParams p;
        p.normalizedSize = 0;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badEps : {0.0, -1e-5, nan, inf, -inf})
    {
        LayernormFwdToleranceParams p;
        p.epsilonLn = badEps;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        LayernormFwdToleranceParams p;
        p.rmsX = badVal;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.varX = badVal;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsScale = badVal;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsBias = badVal;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.outputScale = badVal;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.roundingPoints = {{badVal, 1.0, 1.0}};
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const auto badKind : {LayernormOutputKind::DX,
                              LayernormOutputKind::DSCALE,
                              LayernormOutputKind::DBIAS,
                              static_cast<LayernormOutputKind>(255)})
    {
        LayernormFwdToleranceParams p;
        p.kind = badKind;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(p), std::invalid_argument);
    }
}

TEST(TestLayernormOutputToleranceValidation, RejectsInvalidBackwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        LayernormBwdToleranceParams p;
        p.normalizedSize = 0;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.outerSize = 0;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        LayernormBwdToleranceParams p;
        p.rmsDy = badVal;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsScale = badVal;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsInvVar = badVal;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsXhat = badVal;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.roundingPoints = {{0.1, 1.0, badVal}};
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const auto badKind : {LayernormOutputKind::Y,
                              LayernormOutputKind::MEAN,
                              LayernormOutputKind::INV_VARIANCE,
                              static_cast<LayernormOutputKind>(255)})
    {
        LayernormBwdToleranceParams p;
        p.kind = badKind;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(p), std::invalid_argument);
    }
}

TEST(TestLayernormOutputToleranceValidation, RejectsInvalidCoefficients)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const LayernormFwdToleranceParams fwdParams{};
    const LayernormBwdToleranceParams bwdParams{};

    for(const double badOrder : {0.0, -1.0, nan, inf, -inf})
    {
        LayernormToleranceCoefficients coeffs;
        coeffs.summationOrder = badOrder;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, coeffs),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, coeffs),
                     std::invalid_argument);
    }

    for(const double badLam : {-1.0, nan, inf, -inf})
    {
        LayernormToleranceCoefficients badLambda;
        badLambda.lambda = badLam;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, badLambda),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, badLambda),
                     std::invalid_argument);

        LayernormToleranceCoefficients badPerK;
        badPerK.lambda = 1.0;
        badPerK.lambdaPerQuarticRootK = badLam;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, badPerK),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, badPerK),
                     std::invalid_argument);

        LayernormToleranceCoefficients badMax;
        badMax.lambda = 1.0;
        badMax.lambdaMax = badLam;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, badMax),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, badMax),
                     std::invalid_argument);
    }

    {
        LayernormToleranceCoefficients perKAlone;
        perKAlone.lambdaPerQuarticRootK = 1.0;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, perKAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, perKAlone),
                     std::invalid_argument);

        LayernormToleranceCoefficients maxAlone;
        maxAlone.lambdaMax = 1.0;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, maxAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, maxAlone),
                     std::invalid_argument);

        LayernormToleranceCoefficients maxBelow;
        maxBelow.lambda = 5.0;
        maxBelow.lambdaMax = 4.5;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(fwdParams, maxBelow),
                     std::invalid_argument);
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(bwdParams, maxBelow),
                     std::invalid_argument);
    }
}

TEST(TestLayernormOutputToleranceValidation, ThrowsOnOutputOverflow)
{
    {
        LayernormFwdToleranceParams hugeHalf;
        hugeHalf.kind = LayernormOutputKind::Y;
        hugeHalf.normalizedSize = 64;
        hugeHalf.rmsX = std::sqrt(4.0 / 3.0);
        hugeHalf.varX = 1.0 / 3.0;
        hugeHalf.rmsScale = 1e12;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<half>(hugeHalf), std::overflow_error);

        LayernormFwdToleranceParams hugeFloat = hugeHalf;
        hugeFloat.rmsScale = 1e100;
        EXPECT_THROW(calculateLayernormFwdOutputTolerance<float>(hugeFloat), std::overflow_error);
    }

    {
        LayernormBwdToleranceParams hugeHalf;
        hugeHalf.kind = LayernormOutputKind::DX;
        hugeHalf.normalizedSize = 64;
        hugeHalf.outerSize = 64;
        hugeHalf.rmsDy = 1e12;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<half>(hugeHalf), std::overflow_error);

        LayernormBwdToleranceParams hugeFloat = hugeHalf;
        hugeFloat.rmsDy = 1e100;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(hugeFloat), std::overflow_error);

        LayernormToleranceCoefficients hugeSummation;
        hugeSummation.summationOrder = 1e308;
        LayernormBwdToleranceParams rtolInf;
        rtolInf.normalizedSize = uint64_t{1} << 50;
        EXPECT_THROW(calculateLayernormBwdOutputTolerance<float>(rtolInf, hugeSummation),
                     std::overflow_error);
    }
}
