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
#include <hipdnn_test_sdk/utilities/DynamicTolerancesRMSNorm.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace hipdnn_test_sdk::utilities::rmsnorm;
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
// TestCalculateRMSNormFwdTolerance
// =================================================================================================

struct RMSNormFwdToleranceTestCase
{
    double xMin;
    double xMax;
    double scaleMin;
    double scaleMax;
    int64_t nChannels;
    double biasMin;
    double biasMax;
    double expectedTolerance;
    bool expectThrow = false;

    friend std::ostream& operator<<(std::ostream& os, const RMSNormFwdToleranceTestCase& tc)
    {
        os << "xMin: " << tc.xMin << ", xMax: " << tc.xMax << ", scaleMin: " << tc.scaleMin
           << ", scaleMax: " << tc.scaleMax << ", nChannels: " << tc.nChannels
           << ", biasMin: " << tc.biasMin << ", biasMax: " << tc.biasMax
           << ", expectedTolerance: " << tc.expectedTolerance
           << ", expectThrow: " << (tc.expectThrow ? "true" : "false");
        return os;
    }
};

template <typename T>
std::vector<RMSNormFwdToleranceTestCase> getRMSNormFwdToleranceTestCases();

// RMSNorm tests use computeGamma() from the shared utilities namespace.
// propTol = (computeGamma(C, u) * C * maxAbsX^2 / (2 * C * maxAbsX^2)) * maxAbsScale
//         + NONLINEAR_OPS * u * maxAbsScale
//         + maxAbsBias * u
//         = (gamma / 2 + 5u) * maxAbsScale + maxAbsBias * u

// Float / Float / Float
// For FP32 at small C, computeGamma uses linear bound: nU/(1-nU)
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<float, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1, x=[-1,1], scale=[-1,1], no bias
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gamma(1) / 2.0) + 5.0 * u},
            // C=10, x=[-1,1], scale=[-1,1], no bias
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gamma(10) / 2.0) + 5.0 * u},
            // C=10, x=[-1000,1000], scale=[-1000,1000], no bias
            {-1000.0,
             1000.0,
             -1000.0,
             1000.0,
             10,
             0.0,
             0.0,
             (gamma(10) / 2.0) * 1000.0 + 5.0 * u * 1000.0},
            // C=3, x=[-1,1], scale=[-1,1], bias=[-0.5,0.5]
            {-1.0, 1.0, -1.0, 1.0, 3, -0.5, 0.5, (gamma(3) / 2.0) + 5.0 * u + 0.5 * u}};
}

// Float / Double / Float (Input casting error: inputEpsilon(double) < epsilon(float))
// accTol = gamma * sumAbsProductBound + sumAbsProductBound * epsilon
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<float, double, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, ((gamma(1) + u) / 2.0) + 5.0 * u},
            // C=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, ((gamma(10) + u) / 2.0) + 5.0 * u},
            // Zero input: x=0, all terms vanish
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Half / Float / Float (Output casting error: outputEpsilon(half=2^-10) > epsilon(float=2^-23))
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<half, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uHalf = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gamma(1) / 2.0) + 5.0 * u + 1.0 * uHalf},
            // C=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gamma(10) / 2.0) + 5.0 * u + 1.0 * uHalf},
            // Zero input: output cast term from maxOutputMagnitude=0 vanishes
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Half / Half / Half
// computeGamma selects linear vs statistical based on nU threshold (0.01).
// half epsilon = 2^-10.  C=1: nU=0.00195<0.01 -> linear.  C=10: nU=0.0195>=0.01 -> statistical.
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<half, half, half>>()
{
    auto u = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1: gamma via computeGamma (linear at this nU)
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gamma(1) / 2.0) + 5.0 * u},
            // C=10: gamma via computeGamma (statistical at this nU)
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gamma(10) / 2.0) + 5.0 * u},
            // Zero input: all terms vanish
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Bfloat16 / Float / Float (Output casting error: outputEpsilon(bf16=2^-7) > epsilon(float=2^-23))
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<bfloat16, float, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uBf16 = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gamma(1) / 2.0) + 5.0 * u + 1.0 * uBf16},
            // C=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gamma(10) / 2.0) + 5.0 * u + 1.0 * uBf16},
            // Zero input: output cast from maxOutputMagnitude=0 vanishes
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

// Bfloat16 / Bfloat16 / Bfloat16
// bf16 epsilon = 2^-7.  C=1: nU=0.0156>=0.01 -> statistical.
template <>
std::vector<RMSNormFwdToleranceTestCase>
    getRMSNormFwdToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()
{
    auto u = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const auto gamma = [&](int64_t c) { return computeGamma(static_cast<uint64_t>(c), u); };
    return {// nChannels = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, 0, 0.0, 0.0, 0.0, true},
            // C=1
            {-1.0, 1.0, -1.0, 1.0, 1, 0.0, 0.0, (gamma(1) / 2.0) + 5.0 * u},
            // C=10
            {-1.0, 1.0, -1.0, 1.0, 10, 0.0, 0.0, (gamma(10) / 2.0) + 5.0 * u},
            // Zero input: all terms vanish
            {0.0, 0.0, -1.0, 1.0, 10, 0.0, 0.0, 0.0}};
}

template <typename Out, typename In, typename Comp>
class TestCalculateRMSNormFwdTolerance
    : public ::testing::TestWithParam<RMSNormFwdToleranceTestCase>
{
protected:
    void verifyTolerance()
    {
        const auto& params = GetParam();

        if(params.expectThrow)
        {
            EXPECT_THROW((calculateRMSNormFwdTolerance<Out, In, Comp>(params.xMin,
                                                                      params.xMax,
                                                                      params.scaleMin,
                                                                      params.scaleMax,
                                                                      params.nChannels,
                                                                      params.biasMin,
                                                                      params.biasMax)),
                         std::invalid_argument);
        }
        else
        {
            const auto tol = calculateRMSNormFwdTolerance<Out, In, Comp>(params.xMin,
                                                                         params.xMax,
                                                                         params.scaleMin,
                                                                         params.scaleMax,
                                                                         params.nChannels,
                                                                         params.biasMin,
                                                                         params.biasMax);

            const auto expected = static_cast<float>(params.expectedTolerance);

            EXPECT_NEAR(
                tol, expected, std::max(expected * 0.01f, std::numeric_limits<float>::min()));
        }
    }
};

using TestCalculateRMSNormFwdToleranceFp32 = TestCalculateRMSNormFwdTolerance<float, float, float>;
TEST_P(TestCalculateRMSNormFwdToleranceFp32, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceFp32,
    ::testing::ValuesIn(getRMSNormFwdToleranceTestCases<TypeTriple<float, float, float>>()));

using TestCalculateRMSNormFwdToleranceInputDouble
    = TestCalculateRMSNormFwdTolerance<float, double, float>;
TEST_P(TestCalculateRMSNormFwdToleranceInputDouble, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceInputDouble,
    ::testing::ValuesIn(getRMSNormFwdToleranceTestCases<TypeTriple<float, double, float>>()));

using TestCalculateRMSNormFwdToleranceComputeFloatFp16
    = TestCalculateRMSNormFwdTolerance<half, float, float>;
TEST_P(TestCalculateRMSNormFwdToleranceComputeFloatFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceComputeFloatFp16,
    ::testing::ValuesIn(getRMSNormFwdToleranceTestCases<TypeTriple<half, float, float>>()));

using TestCalculateRMSNormFwdToleranceFp16 = TestCalculateRMSNormFwdTolerance<half, half, half>;
TEST_P(TestCalculateRMSNormFwdToleranceFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceFp16,
    ::testing::ValuesIn(getRMSNormFwdToleranceTestCases<TypeTriple<half, half, half>>()));

using TestCalculateRMSNormFwdToleranceComputeFloatBfp16
    = TestCalculateRMSNormFwdTolerance<bfloat16, float, float>;
TEST_P(TestCalculateRMSNormFwdToleranceComputeFloatBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceComputeFloatBfp16,
    ::testing::ValuesIn(getRMSNormFwdToleranceTestCases<TypeTriple<bfloat16, float, float>>()));

using TestCalculateRMSNormFwdToleranceBfp16
    = TestCalculateRMSNormFwdTolerance<bfloat16, bfloat16, bfloat16>;
TEST_P(TestCalculateRMSNormFwdToleranceBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateRMSNormFwdToleranceBfp16,
    ::testing::ValuesIn(
        getRMSNormFwdToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()));

// Test that calculateRMSNormFwdTolerance catches simulated wrong outputs
TEST(TestCalculateRMSNormFwdTolerance, DetectsFailure)
{
    // C=100, x=[-1,1], scale=[-1,1]
    const std::vector<int64_t> dims = {1, 1, 10, 10};
    const std::vector<int64_t> strides = {100, 100, 10, 1};

    const auto baseline = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualPassing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualFailing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);

    baseline->fillTensorWithValue(1.0f);
    actualPassing->fillTensorWithValue(1.000001f); // Small error (1e-6 < tol ~1.25e-5)
    actualFailing->fillTensorWithValue(1.2f); // Large error

    const auto tol = calculateRMSNormFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 100);

    // For FP32, C=100: tolerance should be small (dominated by nonlinear ops term)
    EXPECT_LT(tol, 0.01f);
    EXPECT_GT(tol, 1e-6f);

    const auto validator = hipdnn_test_sdk::utilities::createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, tol, 0);

    bool valid = validator->allClose(*baseline, *actualPassing);
    EXPECT_TRUE(valid);

    valid = validator->allClose(*baseline, *actualFailing);
    EXPECT_FALSE(valid);
}

// Test that calculateRMSNormFwdTolerance throws when gamma >= 0.5
TEST(TestCalculateRMSNormFwdTolerance, ThrowsOnSingularity)
{
    // For float, epsilon = 2^-23 ~ 1.19e-7.
    // computeGamma switches to statistical at nU >= 0.01.
    // C=5,000,000: nU = 2*5e6*2^-23 ~ 1.19 >= 0.01 -> statistical.
    // gamma = 6 * sqrt(2*5e6) * 2^-23 ~ 6 * 3162 * 1.19e-7 ~ 0.00226 < 0.5 (won't throw).
    // Need much larger C for gamma >= 0.5 with float statistical bound.
    // gamma = 6 * sqrt(2C) * u >= 0.5 -> C >= (0.5 / (6*u))^2 / 2
    // C >= (0.5 / (6 * 1.19e-7))^2 / 2 ~ 2.93e11. Use 3e11.
    EXPECT_THROW(
        (calculateRMSNormFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 300000000000LL)),
        std::overflow_error);

    // For bfloat16, epsilon = 2^-7.  gamma >= 0.5 at much smaller C.
    // gamma = 6*sqrt(2C)*u >= 0.5 -> C >= (0.5/(6*2^-7))^2/2 ~ 68.3. Use C=100.
    EXPECT_THROW(
        (calculateRMSNormFwdTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 100)),
        std::overflow_error);

    // For half, epsilon = 2^-10.  gamma >= 0.5 -> C >= (0.5/(6*2^-10))^2/2 ~ 4370. Use C=5000.
    EXPECT_THROW((calculateRMSNormFwdTolerance<half, half, half>(-1.0, 1.0, -1.0, 1.0, 5000)),
                 std::overflow_error);

    // float/double/float uses float epsilon -> same threshold as float/float/float
    EXPECT_THROW(
        (calculateRMSNormFwdTolerance<float, double, float>(-1.0, 1.0, -1.0, 1.0, 300000000000LL)),
        std::overflow_error);
}

// Test that calculateRMSNormFwdTolerance throws when tolerance exceeds OutputType max
TEST(TestCalculateRMSNormFwdTolerance, ThrowsOnOutputOverflow)
{
    // OutputType = half (max approx 65504)
    // Use very large scale to push tolerance above half max.
    // C=10, x=[-1,1], scale=[-1e8,1e8]
    // output cast term: maxAbsScale * uHalf = 1e8 * 2^-10 ~ 97656 >> 65504
    EXPECT_THROW((calculateRMSNormFwdTolerance<half, float, float>(-1.0, 1.0, -1e8, 1e8, 10)),
                 std::overflow_error);

    // half/half/half with very large scale: propagated tolerance exceeds half max (65504).
    // C=10, x=[-1000,1000], scale=[-1e7,1e7]:
    // gamma(10) ~ 0.0262, tol ~ gamma/2 * 1e7 + 5 * 2^-10 * 1e7 ~ 1.8e5 > 65504
    EXPECT_THROW((calculateRMSNormFwdTolerance<half, half, half>(-1000, 1000, -1e7, 1e7, 10)),
                 std::overflow_error);
}

// Test zero input (x=0) produces a valid small tolerance
TEST(TestCalculateRMSNormFwdTolerance, ZeroInput)
{
    // When x=0, maxAbsX=0, sumAbsProductBound=0, accTol=0
    // propagatedTolerance = 0 + 0 + maxAbsBias * epsilon
    const auto tol = calculateRMSNormFwdTolerance<float, float, float>(0.0, 0.0, -1.0, 1.0, 10);
    EXPECT_EQ(tol, 0.0f);

    // With bias (float)
    const auto tolBias
        = calculateRMSNormFwdTolerance<float, float, float>(0.0, 0.0, -1.0, 1.0, 10, -0.5, 0.5);
    EXPECT_GT(tolBias, 0.0f);

    // Zero input with bfloat16 output casting: outputEpsilon(bf16) > epsilon(float), but
    // maxOutputMagnitude=0, so output cast term also vanishes
    const auto tolBf16
        = calculateRMSNormFwdTolerance<bfloat16, float, float>(0.0, 0.0, -1.0, 1.0, 10);
    EXPECT_EQ(tolBf16, 0.0f);

    // Zero input with bias and half output: bias term + output cast of bias
    const auto uFloat = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uHalf = static_cast<double>(std::numeric_limits<half>::epsilon());
    const auto tolHalfBias
        = calculateRMSNormFwdTolerance<half, float, float>(0.0, 0.0, -1.0, 1.0, 10, -0.5, 0.5);
    // Expected: maxAbsBias * epsilon + maxOutputMagnitude * outputEpsilon
    //         = 0.5 * uFloat + 0.5 * uHalf
    const auto expectedHalfBias = static_cast<float>(0.5 * uFloat + 0.5 * uHalf);
    EXPECT_NEAR(tolHalfBias, expectedHalfBias, 1e-10f);
}

// Sanity check: tolerance scaling behavior with increasing C.
// For small C with FP32, computeGamma uses linear bound -> dominant term ~ C * u
// For BF16, computeGamma uses statistical bound -> dominant term ~ sqrt(C) * u
TEST(TestCalculateRMSNormFwdTolerance, ToleranceScalesWithChannels)
{
    // FP32: tolerance should grow roughly linearly with C (gamma/2 ~ C*u)
    const auto tolFp32C1
        = calculateRMSNormFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 1);
    const auto tolFp32C10
        = calculateRMSNormFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 10);
    const auto tolFp32C100
        = calculateRMSNormFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 100);

    EXPECT_LT(tolFp32C1, tolFp32C10) << "FP32: C=10 should have higher tolerance than C=1";
    EXPECT_LT(tolFp32C10, tolFp32C100) << "FP32: C=100 should have higher tolerance than C=10";

    // Ratio check: C=100 vs C=1 (use wider spread so gamma term dominates the constant 5u)
    const auto ratioFp32 = static_cast<double>(tolFp32C100) / static_cast<double>(tolFp32C1);
    EXPECT_GT(ratioFp32, 10.0) << "FP32: ratio C100/C1 should reflect ~C growth";

    // BF16 (statistical): tolerance should grow ~ sqrt(C)
    // C=100 exceeds gamma >= 0.5 for bf16 (gamma ~ 0.663), so use C=50 as upper bound
    const auto tolBf16C1
        = calculateRMSNormFwdTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 1);
    const auto tolBf16C10
        = calculateRMSNormFwdTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 10);
    const auto tolBf16C50
        = calculateRMSNormFwdTolerance<bfloat16, bfloat16, bfloat16>(-1.0, 1.0, -1.0, 1.0, 50);

    EXPECT_LT(tolBf16C1, tolBf16C10) << "BF16: C=10 should have higher tolerance than C=1";
    EXPECT_LT(tolBf16C10, tolBf16C50) << "BF16: C=50 should have higher tolerance than C=10";

    const auto ratioBf16 = static_cast<double>(tolBf16C10) / static_cast<double>(tolBf16C1);
    EXPECT_GT(ratioBf16, 1.5) << "BF16: ratio C10/C1 should reflect sqrt(C) growth";
}

// =================================================================================================
// TestRMSNormOutputTolerance
// =================================================================================================

using hipdnn_test_sdk::utilities::DEFAULT_FLOAT_SUMMATION_ORDER;
using hipdnn_test_sdk::utilities::RoundingPoint;

template <typename T>
class TestRMSNormOutputTolerance : public ::testing::Test
{
};

using RMSNormOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(TestRMSNormOutputTolerance, RMSNormOutputToleranceTypes, );

TYPED_TEST(TestRMSNormOutputTolerance, ForwardClosedFormExactForAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double cAccum = DEFAULT_FLOAT_SUMMATION_ORDER;

    // Uniform [0, 2]: rms = sqrt(4/3)
    RMSNormFwdToleranceParams baseParams;
    baseParams.normalizedSize = 64;
    baseParams.rmsX = std::sqrt(4.0 / 3.0);
    baseParams.rmsScale = 1.25;
    baseParams.rmsBias = 0.5;
    baseParams.epsilonRms = 1e-5;
    baseParams.outputScale = 1.5;

    const double sqrtC = 8.0;
    const double sk = sqrtC * u32;
    const double invRmsTyp = 1.0 / std::sqrt(4.0 / 3.0 + 1e-5);

    {
        auto pInvRms = baseParams;
        pInvRms.kind = RMSNormOutputKind::INV_RMS;
        const auto tol = calculateRMSNormFwdOutputTolerance<T>(pInvRms);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * sk + 4.0 * u32;
        }
        const double expectedAtol = (cAccum * sk + 4.0 * u32) * invRmsTyp + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto pY = baseParams;
        pY.kind = RMSNormOutputKind::Y;
        const auto tol = calculateRMSNormFwdOutputTolerance<T>(pY);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * sk + 6.0 * u32;
        }
        const double expectedAtol
            = (cAccum * sk + 6.0 * u32) * baseParams.rmsScale * baseParams.outputScale
              + u32 * baseParams.rmsBias * baseParams.outputScale + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        // Verify bias contributes specifically u_c * rmsBias * outputScale
        auto pNoBias = pY;
        pNoBias.rmsBias = 0.0;
        const auto tolNoBias = calculateRMSNormFwdOutputTolerance<T>(pNoBias);
        EXPECT_NEAR(
            tol.atol - tolNoBias.atol, u32 * baseParams.rmsBias * baseParams.outputScale, 1e-12);
    }
}

TYPED_TEST(TestRMSNormOutputTolerance, BackwardClosedFormExactForAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double cAccum = DEFAULT_FLOAT_SUMMATION_ORDER;

    RMSNormBwdToleranceParams baseParams;
    baseParams.normalizedSize = 64;
    baseParams.outerSize = 144;
    baseParams.rmsDy = std::sqrt(4.0 / 3.0);
    baseParams.rmsScale = 1.25;
    baseParams.rmsInvRms = std::sqrt(3.0 / 4.0);
    baseParams.rmsXhat = 1.1;

    const double sqrtC = 8.0;
    const double sqrtO = 12.0;
    const double skC = sqrtC * u32;
    const double skO = sqrtO * u32;

    {
        auto pDbias = baseParams;
        pDbias.kind = RMSNormOutputKind::DBIAS;
        const auto tol = calculateRMSNormBwdOutputTolerance<T>(pDbias);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skO;
        }
        const double expectedAtol = cAccum * skO * (sqrtO * baseParams.rmsDy) + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        pDbias.normalizedSize = 4096;
        const auto tolDiffC = calculateRMSNormBwdOutputTolerance<T>(pDbias);
        EXPECT_DOUBLE_EQ(tolDiffC.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffC.rtol, tol.rtol);
    }

    {
        auto pDscale = baseParams;
        pDscale.kind = RMSNormOutputKind::DSCALE;
        const auto tol = calculateRMSNormBwdOutputTolerance<T>(pDscale);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skO;
        }
        const double expectedAtol
            = cAccum * skO * (sqrtO * baseParams.rmsXhat * baseParams.rmsDy) + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        pDscale.normalizedSize = 4096;
        const auto tolDiffC = calculateRMSNormBwdOutputTolerance<T>(pDscale);
        EXPECT_DOUBLE_EQ(tolDiffC.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffC.rtol, tol.rtol);
    }

    {
        auto pDx = baseParams;
        pDx.kind = RMSNormOutputKind::DX;
        const auto tol = calculateRMSNormBwdOutputTolerance<T>(pDx);
        const double sigDx = baseParams.rmsScale * baseParams.rmsInvRms * baseParams.rmsDy
                             * (1.0 + baseParams.rmsXhat);
        double expectedRtol = 2.0 * eps;
        if constexpr(std::is_same_v<T, float>)
        {
            expectedRtol += cAccum * skC + 6.0 * u32;
        }
        const double expectedAtol = (cAccum * skC + 6.0 * u32) * sigDx + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);

        pDx.outerSize = 4096;
        const auto tolDiffO = calculateRMSNormBwdOutputTolerance<T>(pDx);
        EXPECT_DOUBLE_EQ(tolDiffO.atol, tol.atol);
        EXPECT_DOUBLE_EQ(tolDiffO.rtol, tol.rtol);
    }
}

TYPED_TEST(TestRMSNormOutputTolerance, ForwardHasNoMeanSubtractionCancellation)
{
    using T = TypeParam;

    // Zero-mean U[-1, 1] vs shifted U[999, 1001]
    RMSNormFwdToleranceParams zeroMean;
    zeroMean.normalizedSize = 64;
    zeroMean.rmsX = std::sqrt(1.0 / 3.0);
    zeroMean.rmsScale = 1.25;
    zeroMean.rmsBias = 0.5;
    zeroMean.epsilonRms = 1e-5;

    auto shifted = zeroMean;
    shifted.rmsX = std::sqrt(1e6 + 1.0 / 3.0);

    zeroMean.kind = RMSNormOutputKind::Y;
    shifted.kind = RMSNormOutputKind::Y;
    const auto tolYZero = calculateRMSNormFwdOutputTolerance<T>(zeroMean);
    const auto tolYShifted = calculateRMSNormFwdOutputTolerance<T>(shifted);
    EXPECT_DOUBLE_EQ(tolYShifted.atol, tolYZero.atol);
    EXPECT_DOUBLE_EQ(tolYShifted.rtol, tolYZero.rtol);

    zeroMean.kind = RMSNormOutputKind::INV_RMS;
    shifted.kind = RMSNormOutputKind::INV_RMS;
    const auto tolInvZero = calculateRMSNormFwdOutputTolerance<T>(zeroMean);
    const auto tolInvShifted = calculateRMSNormFwdOutputTolerance<T>(shifted);
    EXPECT_LT(tolInvShifted.atol, tolInvZero.atol);
    EXPECT_DOUBLE_EQ(tolInvShifted.rtol, tolInvZero.rtol);
}

TYPED_TEST(TestRMSNormOutputTolerance, ComputeInDoubleTightensForwardAndBackward)
{
    using T = TypeParam;

    {
        RMSNormFwdToleranceParams fwdFloat;
        fwdFloat.normalizedSize = 64;
        fwdFloat.rmsX = std::sqrt(4.0 / 3.0);
        fwdFloat.rmsScale = 1.5;
        fwdFloat.rmsBias = 0.5;
        auto fwdDouble = fwdFloat;
        fwdDouble.computeInDouble = true;

        for(const auto kind : {RMSNormOutputKind::Y, RMSNormOutputKind::INV_RMS})
        {
            fwdFloat.kind = kind;
            fwdDouble.kind = kind;
            const auto tolF = calculateRMSNormFwdOutputTolerance<T>(fwdFloat);
            const auto tolD = calculateRMSNormFwdOutputTolerance<T>(fwdDouble);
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
        RMSNormBwdToleranceParams bwdFloat;
        bwdFloat.normalizedSize = 64;
        bwdFloat.outerSize = 64;
        bwdFloat.rmsDy = std::sqrt(4.0 / 3.0);
        bwdFloat.rmsScale = 1.5;
        bwdFloat.rmsInvRms = std::sqrt(3.0 / 4.0);
        bwdFloat.rmsXhat = 1.1;
        auto bwdDouble = bwdFloat;
        bwdDouble.computeInDouble = true;

        for(const auto kind :
            {RMSNormOutputKind::DX, RMSNormOutputKind::DSCALE, RMSNormOutputKind::DBIAS})
        {
            bwdFloat.kind = kind;
            bwdDouble.kind = kind;
            const auto tolF = calculateRMSNormBwdOutputTolerance<T>(bwdFloat);
            const auto tolD = calculateRMSNormBwdOutputTolerance<T>(bwdDouble);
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

TYPED_TEST(TestRMSNormOutputTolerance, OutputScaleAndRoundingPointsPriceAdditively)
{
    using T = TypeParam;
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double bf16Eps = std::ldexp(1.0, -7);
    const double halfEps = std::ldexp(1.0, -10);
    const std::vector<RoundingPoint> points = {{bf16Eps, 2.0, 1.5}, {halfEps, 1.0, 0.5}};
    const double expectedPointDelta = 1.5 * bf16Eps * 2.0 + 0.5 * halfEps * 1.0;

    {
        RMSNormFwdToleranceParams fwdParams;
        fwdParams.kind = RMSNormOutputKind::Y;
        fwdParams.normalizedSize = 64;
        fwdParams.rmsX = std::sqrt(4.0 / 3.0);
        fwdParams.rmsScale = 1.5;
        fwdParams.rmsBias = 0.5;
        fwdParams.outputScale = 1.0;
        const auto scale1 = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
        fwdParams.outputScale = 2.5;
        const auto scale25 = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
        EXPECT_NEAR((scale25.atol - minNormal) / (scale1.atol - minNormal), 2.5, 1e-12);

        fwdParams.roundingPoints = points;
        const auto withPoints = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
        EXPECT_NEAR(withPoints.atol - scale25.atol, expectedPointDelta, 1e-12);
        EXPECT_DOUBLE_EQ(withPoints.rtol, scale25.rtol);
    }

    {
        RMSNormBwdToleranceParams bwdParams;
        bwdParams.normalizedSize = 64;
        bwdParams.outerSize = 64;
        bwdParams.rmsDy = std::sqrt(4.0 / 3.0);
        bwdParams.rmsScale = 1.5;
        bwdParams.rmsInvRms = std::sqrt(3.0 / 4.0);
        bwdParams.rmsXhat = 1.1;

        for(const auto kind :
            {RMSNormOutputKind::DX, RMSNormOutputKind::DSCALE, RMSNormOutputKind::DBIAS})
        {
            bwdParams.kind = kind;
            bwdParams.roundingPoints.clear();
            const auto without = calculateRMSNormBwdOutputTolerance<T>(bwdParams);
            bwdParams.roundingPoints = points;
            const auto with = calculateRMSNormBwdOutputTolerance<T>(bwdParams);
            EXPECT_NEAR(with.atol - without.atol, expectedPointDelta, 1e-12);
            EXPECT_DOUBLE_EQ(with.rtol, without.rtol);
        }
    }
}

TYPED_TEST(TestRMSNormOutputTolerance, EngineCoefficientsAdjustAccumulationAndLambda)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());

    RMSNormToleranceCoefficients sumCoeffs;
    sumCoeffs.summationOrder = 8.0;

    RMSNormToleranceCoefficients lamCoeffs;
    lamCoeffs.lambda = 2.0;
    lamCoeffs.lambdaPerQuarticRootK = 3.0;
    lamCoeffs.lambdaMax = 9.0;

    {
        RMSNormFwdToleranceParams fwdParams;
        fwdParams.normalizedSize = 16;
        fwdParams.rmsX = std::sqrt(4.0 / 3.0);
        fwdParams.rmsScale = 1.25;
        fwdParams.rmsBias = 0.5;

        for(const auto kind : {RMSNormOutputKind::Y, RMSNormOutputKind::INV_RMS})
        {
            fwdParams.kind = kind;
            const auto base = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
            const auto sumWider = calculateRMSNormFwdOutputTolerance<T>(fwdParams, sumCoeffs);
            const auto lamWider = calculateRMSNormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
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

        fwdParams.kind = RMSNormOutputKind::Y;
        const double sigY = (fwdParams.rmsScale + fwdParams.rmsBias) * fwdParams.outputScale;
        fwdParams.normalizedSize = 16;
        const auto base16 = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
        const auto lam16 = calculateRMSNormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
        EXPECT_NEAR(lam16.atol - base16.atol, 8.0 * eps * sigY, 1e-12);

        fwdParams.normalizedSize = 256;
        const auto base256 = calculateRMSNormFwdOutputTolerance<T>(fwdParams);
        const auto lam256 = calculateRMSNormFwdOutputTolerance<T>(fwdParams, lamCoeffs);
        EXPECT_NEAR(lam256.atol - base256.atol, 9.0 * eps * sigY, 1e-12);
    }

    {
        RMSNormBwdToleranceParams bwdParams;
        bwdParams.normalizedSize = 16;
        bwdParams.outerSize = 256;
        bwdParams.rmsDy = std::sqrt(4.0 / 3.0);
        bwdParams.rmsScale = 1.25;
        bwdParams.rmsInvRms = std::sqrt(3.0 / 4.0);
        bwdParams.rmsXhat = 1.1;

        bwdParams.kind = RMSNormOutputKind::DX;
        const double sigDx = bwdParams.rmsScale * bwdParams.rmsInvRms * bwdParams.rmsDy
                             * (1.0 + bwdParams.rmsXhat);
        const auto baseDx = calculateRMSNormBwdOutputTolerance<T>(bwdParams);
        const auto lamDx = calculateRMSNormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDx.atol - baseDx.atol, 8.0 * eps * sigDx, 1e-12);

        bwdParams.kind = RMSNormOutputKind::DBIAS;
        const double sDbias = std::sqrt(256.0) * bwdParams.rmsDy;
        const auto baseDbias = calculateRMSNormBwdOutputTolerance<T>(bwdParams);
        const auto lamDbias = calculateRMSNormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDbias.atol - baseDbias.atol, 9.0 * eps * sDbias, 1e-12);

        bwdParams.kind = RMSNormOutputKind::DSCALE;
        const double sDscale = std::sqrt(256.0) * bwdParams.rmsXhat * bwdParams.rmsDy;
        const auto baseDscale = calculateRMSNormBwdOutputTolerance<T>(bwdParams);
        const auto lamDscale = calculateRMSNormBwdOutputTolerance<T>(bwdParams, lamCoeffs);
        EXPECT_NEAR(lamDscale.atol - baseDscale.atol, 9.0 * eps * sDscale, 1e-12);
    }
}

// =================================================================================================
// TestRMSNormOutputToleranceValidation
// =================================================================================================

TEST(TestRMSNormOutputToleranceValidation, RejectsInvalidForwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        RMSNormFwdToleranceParams p;
        p.normalizedSize = 0;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badEps : {0.0, -1e-5, nan, inf, -inf})
    {
        RMSNormFwdToleranceParams p;
        p.epsilonRms = badEps;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        RMSNormFwdToleranceParams p;
        p.rmsX = badVal;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsScale = badVal;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsBias = badVal;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.outputScale = badVal;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.roundingPoints = {{badVal, 1.0, 1.0}};
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const auto badKind : {RMSNormOutputKind::DX,
                              RMSNormOutputKind::DSCALE,
                              RMSNormOutputKind::DBIAS,
                              static_cast<RMSNormOutputKind>(255)})
    {
        RMSNormFwdToleranceParams p;
        p.kind = badKind;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(p), std::invalid_argument);
    }
}

TEST(TestRMSNormOutputToleranceValidation, RejectsInvalidBackwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        RMSNormBwdToleranceParams p;
        p.normalizedSize = 0;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.outerSize = 0;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        RMSNormBwdToleranceParams p;
        p.rmsDy = badVal;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsScale = badVal;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsInvRms = badVal;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.rmsXhat = badVal;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);

        p = {};
        p.roundingPoints = {{0.1, 1.0, badVal}};
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);
    }

    for(const auto badKind :
        {RMSNormOutputKind::Y, RMSNormOutputKind::INV_RMS, static_cast<RMSNormOutputKind>(255)})
    {
        RMSNormBwdToleranceParams p;
        p.kind = badKind;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(p), std::invalid_argument);
    }
}

TEST(TestRMSNormOutputToleranceValidation, RejectsInvalidCoefficients)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const RMSNormFwdToleranceParams fwdParams{};
    const RMSNormBwdToleranceParams bwdParams{};

    for(const double badOrder : {0.0, -1.0, nan, inf, -inf})
    {
        RMSNormToleranceCoefficients coeffs;
        coeffs.summationOrder = badOrder;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, coeffs),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, coeffs),
                     std::invalid_argument);
    }

    for(const double badLam : {-1.0, nan, inf, -inf})
    {
        RMSNormToleranceCoefficients badLambda;
        badLambda.lambda = badLam;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, badLambda),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, badLambda),
                     std::invalid_argument);

        RMSNormToleranceCoefficients badPerK;
        badPerK.lambda = 1.0;
        badPerK.lambdaPerQuarticRootK = badLam;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, badPerK),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, badPerK),
                     std::invalid_argument);

        RMSNormToleranceCoefficients badMax;
        badMax.lambda = 1.0;
        badMax.lambdaMax = badLam;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, badMax),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, badMax),
                     std::invalid_argument);
    }

    {
        RMSNormToleranceCoefficients perKAlone;
        perKAlone.lambdaPerQuarticRootK = 1.0;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, perKAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, perKAlone),
                     std::invalid_argument);

        RMSNormToleranceCoefficients maxAlone;
        maxAlone.lambdaMax = 1.0;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, maxAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, maxAlone),
                     std::invalid_argument);

        RMSNormToleranceCoefficients maxBelow;
        maxBelow.lambda = 5.0;
        maxBelow.lambdaMax = 4.5;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(fwdParams, maxBelow),
                     std::invalid_argument);
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(bwdParams, maxBelow),
                     std::invalid_argument);
    }
}

TEST(TestRMSNormOutputToleranceValidation, ThrowsOnOutputOverflow)
{
    {
        RMSNormFwdToleranceParams hugeHalf;
        hugeHalf.kind = RMSNormOutputKind::Y;
        hugeHalf.normalizedSize = 64;
        hugeHalf.rmsX = std::sqrt(4.0 / 3.0);
        hugeHalf.rmsScale = 1e12;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<half>(hugeHalf), std::overflow_error);

        RMSNormFwdToleranceParams hugeFloat = hugeHalf;
        hugeFloat.rmsScale = 1e100;
        EXPECT_THROW(calculateRMSNormFwdOutputTolerance<float>(hugeFloat), std::overflow_error);
    }

    {
        RMSNormBwdToleranceParams hugeHalf;
        hugeHalf.kind = RMSNormOutputKind::DX;
        hugeHalf.normalizedSize = 64;
        hugeHalf.outerSize = 64;
        hugeHalf.rmsDy = 1e12;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<half>(hugeHalf), std::overflow_error);

        RMSNormBwdToleranceParams hugeFloat = hugeHalf;
        hugeFloat.rmsDy = 1e100;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(hugeFloat), std::overflow_error);

        RMSNormToleranceCoefficients hugeSummation;
        hugeSummation.summationOrder = 1e308;
        RMSNormBwdToleranceParams rtolInf;
        rtolInf.normalizedSize = uint64_t{1} << 50;
        EXPECT_THROW(calculateRMSNormBwdOutputTolerance<float>(rtolInf, hugeSummation),
                     std::overflow_error);
    }
}
