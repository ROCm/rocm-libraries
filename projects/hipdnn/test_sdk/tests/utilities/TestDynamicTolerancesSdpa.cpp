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
#include <hipdnn_test_sdk/utilities/DynamicTolerancesSdpa.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace hipdnn_test_sdk::utilities::sdpa;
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
// TestCalculateSdpaFwdTolerance
// =================================================================================================

struct SdpaFwdToleranceTestCase
{
    double qMin;
    double qMax;
    double kMin;
    double kMax;
    double vMin;
    double vMax;
    int64_t headDim;
    int64_t seqKv;
    std::optional<double> scale;
    double expectedTolerance;
    bool expectThrow = false;

    friend std::ostream& operator<<(std::ostream& os, const SdpaFwdToleranceTestCase& tc)
    {
        os << "qMin: " << tc.qMin << ", qMax: " << tc.qMax << ", kMin: " << tc.kMin
           << ", kMax: " << tc.kMax << ", vMin: " << tc.vMin << ", vMax: " << tc.vMax
           << ", headDim: " << tc.headDim << ", seqKv: " << tc.seqKv << ", scale: ";
        if(tc.scale.has_value())
        {
            os << tc.scale.value();
        }
        else
        {
            os << "nullopt";
        }
        os << ", expectedTolerance: " << tc.expectedTolerance
           << ", expectThrow: " << (tc.expectThrow ? "true" : "false");
        return os;
    }
};

template <typename T>
std::vector<SdpaFwdToleranceTestCase> getSdpaFwdToleranceTestCases();

// Helper: compute the expected SDPA tolerance given parameters and epsilon.
// totalTolerance = scoreError * maxAbsV + softmaxError * maxAbsV + pvAccumError
//
// scoreError = gammaD * D * maxAbsQ * maxAbsK * absScale
//            + D * maxAbsQ * maxAbsK * absScale * epsilon
// softmaxError = gammaSkv + (Skv + 1) * epsilon
// pvAccumError = gammaSkv * maxAbsV
static double expectedSdpaTolerance(double maxAbsQ,
                                    double maxAbsK,
                                    double maxAbsV,
                                    int64_t headDim,
                                    int64_t seqKv,
                                    double absScale,
                                    double epsilon)
{
    const auto d = static_cast<uint64_t>(headDim);
    const auto skv = static_cast<uint64_t>(seqKv);

    const auto gammaD = computeGamma(d, epsilon);
    const auto gammaSkv = computeGamma(skv, epsilon);

    const double sumAbsProductBoundQk = static_cast<double>(d) * maxAbsQ * maxAbsK;

    const double scoreError
        = gammaD * sumAbsProductBoundQk * absScale + sumAbsProductBoundQk * absScale * epsilon;

    const double softmaxError = gammaSkv + (static_cast<double>(skv) + 1.0) * epsilon;

    const double pvAccumError = gammaSkv * maxAbsV;

    return scoreError * maxAbsV + softmaxError * maxAbsV + pvAccumError;
}

// Float / Float / Float
// For FP32 at small D and Skv, computeGamma uses linear bound: nU/(1-nU)
template <>
std::vector<SdpaFwdToleranceTestCase>
    getSdpaFwdToleranceTestCases<TypeTriple<float, float, float>>()
{
    const auto u = static_cast<double>(std::numeric_limits<float>::epsilon());

    // headDim=0 => throws
    // seqKv=0 => throws
    // D=8, Skv=4, x/k/v in [-1,1], default scale = 1.0
    const double absScaleDefault = 1.0; // no scale given: no scaling

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // seqKv = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 0, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1], default scale
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u)},
            // D=64, Skv=128, all in [-1,1], default scale
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             64,
             128,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 64, 128, absScaleDefault, u)},
            // D=8, Skv=4, all in [0,1], default scale (matches test tensor init range)
            {0.0,
             1.0,
             0.0,
             1.0,
             0.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u)},
            // Custom scale = 1.0
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             1.0,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, 1.0, u)}};
}

// Float / Double / Float (Input casting: inputEpsilon(double) < epsilon(float))
// Adds per-stage casting errors:
//   castErrorQkt = 2 * sumAbsProductBoundQk * absScale * epsilon -> * maxAbsV
//   castErrorPv  = 1 * maxAbsV * epsilon
template <>
std::vector<SdpaFwdToleranceTestCase>
    getSdpaFwdToleranceTestCases<TypeTriple<float, double, float>>()
{
    auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const double absScaleDefault = 1.0; // no scale given: no scaling

    const auto expectedWithCast = [&](int64_t headDimVal, int64_t seqKvVal, double absScale) {
        const double base = expectedSdpaTolerance(1.0, 1.0, 1.0, headDimVal, seqKvVal, absScale, u);
        const double sumAbsProductBoundQk = static_cast<double>(headDimVal) * 1.0 * 1.0;
        const double castQkt = 2.0 * sumAbsProductBoundQk * absScale * u; // * maxAbsV=1
        const double castPv = 1.0 * 1.0 * u; // maxAbsV * epsilon
        return base + castQkt * 1.0 + castPv;
    };

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1], default scale
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedWithCast(8, 4, absScaleDefault)},
            // D=64, Skv=128, all in [-1,1]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             64,
             128,
             std::nullopt,
             expectedWithCast(64, 128, absScaleDefault)},
            // Zero V: all error terms involving maxAbsV vanish
            {-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4, std::nullopt, 0.0}};
}

// Half / Float / Float (Output casting: outputEpsilon(half=2^-10) > epsilon(float=2^-23))
// Adds: maxAbsV * outputEpsilon
template <>
std::vector<SdpaFwdToleranceTestCase> getSdpaFwdToleranceTestCases<TypeTriple<half, float, float>>()
{
    const auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uHalf = static_cast<double>(std::numeric_limits<half>::epsilon());
    const double absScaleDefault = 1.0; // no scale given: no scaling

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u) + 1.0 * uHalf},
            // Zero V: base tolerance vanishes, output cast also vanishes (maxOutputMagnitude=0)
            {-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4, std::nullopt, 0.0}};
}

// Half / Half / Half
// half epsilon = 2^-10. D=8: nU = 2*8*2^-10 = 0.015625 >= 0.01 -> statistical.
template <>
std::vector<SdpaFwdToleranceTestCase> getSdpaFwdToleranceTestCases<TypeTriple<half, half, half>>()
{
    const auto u = static_cast<double>(std::numeric_limits<half>::epsilon());
    const double absScaleDefault = 1.0; // no scale given: no scaling

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u)},
            // Zero V: all terms vanish
            {-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4, std::nullopt, 0.0}};
}

// Bfloat16 / Float / Float (Output casting: outputEpsilon(bf16=2^-7) > epsilon(float=2^-23))
template <>
std::vector<SdpaFwdToleranceTestCase>
    getSdpaFwdToleranceTestCases<TypeTriple<bfloat16, float, float>>()
{
    const auto u = static_cast<double>(std::numeric_limits<float>::epsilon());
    const auto uBf16 = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const double absScaleDefault = 1.0; // no scale given: no scaling

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u) + 1.0 * uBf16},
            // Zero V: output cast vanishes too
            {-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4, std::nullopt, 0.0}};
}

// Bfloat16 / Bfloat16 / Bfloat16
// bf16 epsilon = 2^-7. D=1: nU = 2*1*2^-7 = 0.015625 >= 0.01 -> statistical.
template <>
std::vector<SdpaFwdToleranceTestCase>
    getSdpaFwdToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()
{
    const auto u = static_cast<double>(std::numeric_limits<bfloat16>::epsilon());
    const double absScaleDefault = 1.0; // no scale given: no scaling

    return {// headDim = 0 => throws
            {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0, 4, std::nullopt, 0.0, true},
            // D=8, Skv=4, all in [-1,1]
            {-1.0,
             1.0,
             -1.0,
             1.0,
             -1.0,
             1.0,
             8,
             4,
             std::nullopt,
             expectedSdpaTolerance(1.0, 1.0, 1.0, 8, 4, absScaleDefault, u)},
            // Zero V: all terms vanish
            {-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4, std::nullopt, 0.0}};
}

template <typename Out, typename In, typename Comp>
class TestCalculateSdpaFwdTolerance : public ::testing::TestWithParam<SdpaFwdToleranceTestCase>
{
protected:
    void verifyTolerance()
    {
        const auto& params = GetParam();

        if(params.expectThrow)
        {
            EXPECT_THROW((calculateSdpaFwdTolerance<Out, In, Comp>(params.qMin,
                                                                   params.qMax,
                                                                   params.kMin,
                                                                   params.kMax,
                                                                   params.vMin,
                                                                   params.vMax,
                                                                   params.headDim,
                                                                   params.seqKv,
                                                                   params.scale)),
                         std::invalid_argument);
        }
        else
        {
            const auto tol = calculateSdpaFwdTolerance<Out, In, Comp>(params.qMin,
                                                                      params.qMax,
                                                                      params.kMin,
                                                                      params.kMax,
                                                                      params.vMin,
                                                                      params.vMax,
                                                                      params.headDim,
                                                                      params.seqKv,
                                                                      params.scale);

            const auto expected = static_cast<float>(params.expectedTolerance);

            EXPECT_NEAR(
                tol, expected, std::max(expected * 0.01f, std::numeric_limits<float>::min()));
        }
    }
};

using TestCalculateSdpaFwdToleranceFp32 = TestCalculateSdpaFwdTolerance<float, float, float>;
TEST_P(TestCalculateSdpaFwdToleranceFp32, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceFp32,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<float, float, float>>()));

using TestCalculateSdpaFwdToleranceInputDouble
    = TestCalculateSdpaFwdTolerance<float, double, float>;
TEST_P(TestCalculateSdpaFwdToleranceInputDouble, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceInputDouble,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<float, double, float>>()));

using TestCalculateSdpaFwdToleranceComputeFloatFp16
    = TestCalculateSdpaFwdTolerance<half, float, float>;
TEST_P(TestCalculateSdpaFwdToleranceComputeFloatFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceComputeFloatFp16,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<half, float, float>>()));

using TestCalculateSdpaFwdToleranceFp16 = TestCalculateSdpaFwdTolerance<half, half, half>;
TEST_P(TestCalculateSdpaFwdToleranceFp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceFp16,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<half, half, half>>()));

using TestCalculateSdpaFwdToleranceComputeFloatBfp16
    = TestCalculateSdpaFwdTolerance<bfloat16, float, float>;
TEST_P(TestCalculateSdpaFwdToleranceComputeFloatBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceComputeFloatBfp16,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<bfloat16, float, float>>()));

using TestCalculateSdpaFwdToleranceBfp16
    = TestCalculateSdpaFwdTolerance<bfloat16, bfloat16, bfloat16>;
TEST_P(TestCalculateSdpaFwdToleranceBfp16, VerifyTolerance)
{
    this->verifyTolerance();
}
INSTANTIATE_TEST_SUITE_P(
    Smoke,
    TestCalculateSdpaFwdToleranceBfp16,
    ::testing::ValuesIn(getSdpaFwdToleranceTestCases<TypeTriple<bfloat16, bfloat16, bfloat16>>()));

// Test that calculateSdpaFwdTolerance catches simulated wrong outputs
TEST(TestCalculateSdpaFwdTolerance, DetectsFailure)
{
    // D=8, Skv=4, all in [-1,1]
    const std::vector<int64_t> dims = {1, 1, 4, 8}; // [B, H, Sq, D]
    const std::vector<int64_t> strides = {32, 32, 8, 1};

    const auto baseline = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualPassing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);
    const auto actualFailing = hipdnn_data_sdk::utilities::createTensor<float>(dims, strides);

    baseline->fillTensorWithValue(0.5f);
    actualPassing->fillTensorWithValue(0.500001f); // Small error
    actualFailing->fillTensorWithValue(1.5f); // Large error

    const auto tol
        = calculateSdpaFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 4);

    // Tolerance should be small but nonzero for FP32
    EXPECT_LT(tol, 0.01f);
    EXPECT_GT(tol, 1e-7f);

    const auto validator = hipdnn_test_sdk::utilities::createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, tol, 0);

    bool valid = validator->allClose(*baseline, *actualPassing);
    EXPECT_TRUE(valid);

    valid = validator->allClose(*baseline, *actualFailing);
    EXPECT_FALSE(valid);
}

// Test that calculateSdpaFwdTolerance throws when gamma >= 0.5
TEST(TestCalculateSdpaFwdTolerance, ThrowsOnSingularity)
{
    // For float, epsilon = 2^-23. gamma >= 0.5 with statistical bound at C ~ 2.93e11.
    // headDim triggers gamma_D validation first.
    EXPECT_THROW((calculateSdpaFwdTolerance<float, float, float>(
                     -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 300000000000LL, 4)),
                 std::overflow_error);

    // seqKv triggers gamma_Skv validation.
    EXPECT_THROW((calculateSdpaFwdTolerance<float, float, float>(
                     -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 300000000000LL)),
                 std::overflow_error);

    // For bfloat16, epsilon = 2^-7. gamma >= 0.5 at C ~ 68.
    EXPECT_THROW((calculateSdpaFwdTolerance<bfloat16, bfloat16, bfloat16>(
                     -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 100, 4)),
                 std::overflow_error);

    // For half, epsilon = 2^-10. gamma >= 0.5 at C ~ 4370.
    EXPECT_THROW(
        (calculateSdpaFwdTolerance<half, half, half>(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 5000, 4)),
        std::overflow_error);
}

// Test that calculateSdpaFwdTolerance throws when tolerance exceeds OutputType max
TEST(TestCalculateSdpaFwdTolerance, ThrowsOnOutputOverflow)
{
    // OutputType = half (max approx 65504)
    // Use very large V to push output cast term above half max.
    // maxAbsV = 1e8, output cast = 1e8 * 2^-10 ~ 97656 > 65504
    EXPECT_THROW(
        (calculateSdpaFwdTolerance<half, float, float>(-1.0, 1.0, -1.0, 1.0, -1e8, 1e8, 8, 4)),
        std::overflow_error);
}

// Test zero V input produces zero tolerance
TEST(TestCalculateSdpaFwdTolerance, ZeroVInput)
{
    // When V=0, maxAbsV=0. All output terms are proportional to maxAbsV => tolerance = 0.
    const auto tol
        = calculateSdpaFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4);
    EXPECT_EQ(tol, 0.0f);

    // With bfloat16 output: output cast of maxAbsV=0 also vanishes
    const auto tolBf16
        = calculateSdpaFwdTolerance<bfloat16, float, float>(-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4);
    EXPECT_EQ(tolBf16, 0.0f);

    // With input casting (double -> float): cast errors also scale by maxAbsV => 0
    const auto tolCast
        = calculateSdpaFwdTolerance<float, double, float>(-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 8, 4);
    EXPECT_EQ(tolCast, 0.0f);
}

// Sanity check: tolerance scaling behavior with increasing dimensions.
// Stage 1 (Q@K^T) scales with D. Stages 2+3 (softmax + P@V) scale with Skv.
TEST(TestCalculateSdpaFwdTolerance, ToleranceScalesWithDimensions)
{
    // FP32: varying headDim (D) with fixed Skv=4, scale=1.0 to isolate Stage 1
    const auto tolD1 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1, 4, 1.0);
    const auto tolD10 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 10, 4, 1.0);
    const auto tolD100 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 100, 4, 1.0);

    EXPECT_LT(tolD1, tolD10) << "FP32: D=10 should have higher tolerance than D=1";
    EXPECT_LT(tolD10, tolD100) << "FP32: D=100 should have higher tolerance than D=10";

    // Verify D dominates Stage 1: ratio D100/D1 should reflect D growth
    const auto ratioD = static_cast<double>(tolD100) / static_cast<double>(tolD1);
    EXPECT_GT(ratioD, 5.0) << "FP32: ratio D100/D1 should reflect D growth in Stage 1";

    // FP32: varying seqKv (Skv) with fixed D=8, scale=1.0 to isolate Stages 2+3
    const auto tolSkv1 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 1, 1.0);
    const auto tolSkv10 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 10, 1.0);
    const auto tolSkv100 = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 8, 100, 1.0);

    EXPECT_LT(tolSkv1, tolSkv10) << "FP32: Skv=10 should have higher tolerance than Skv=1";
    EXPECT_LT(tolSkv10, tolSkv100) << "FP32: Skv=100 should have higher tolerance than Skv=10";

    // BF16: verify tolerance grows with D (statistical bound -> sqrt(D) growth)
    const auto tolBf16D1 = calculateSdpaFwdTolerance<bfloat16, bfloat16, bfloat16>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1, 4, 1.0);
    const auto tolBf16D10 = calculateSdpaFwdTolerance<bfloat16, bfloat16, bfloat16>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 10, 4, 1.0);
    // D=50 stays under gamma_D < 0.5 for bf16 (gamma = 6*sqrt(100)*2^-7 ~ 0.469)
    const auto tolBf16D50 = calculateSdpaFwdTolerance<bfloat16, bfloat16, bfloat16>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 50, 4, 1.0);

    EXPECT_LT(tolBf16D1, tolBf16D10) << "BF16: D=10 should have higher tolerance than D=1";
    EXPECT_LT(tolBf16D10, tolBf16D50) << "BF16: D=50 should have higher tolerance than D=10";
}

// Test custom scale vs default scale
TEST(TestCalculateSdpaFwdTolerance, CustomScaleVsDefault)
{
    // No scale given: 1.0 (no scaling), as in cuDNN.
    const auto tolDefault
        = calculateSdpaFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 64, 128);
    const auto tolScaleOne = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 64, 128, 1.0);
    EXPECT_EQ(tolDefault, tolScaleOne);

    // Custom scale = 8.0 (8x larger than the default)
    const auto tolLargeScale = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 64, 128, 8.0);

    // Larger scale amplifies Stage 1 score error, so tolerance should be larger
    EXPECT_GT(tolLargeScale, tolDefault)
        << "Larger scale should produce larger tolerance (Stage 1 amplified)";

    // Custom scale = 0.0 should produce a valid (small) tolerance, not trigger default
    const auto tolZeroScale = calculateSdpaFwdTolerance<float, float, float>(
        -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 64, 128, 0.0);

    EXPECT_LT(tolZeroScale, tolDefault)
        << "scale=0.0 zeroes Stage 1, should be smaller than default";
}

// D=1 and Skv=1: minimal accumulation, tolerance should be very small for FP32
TEST(TestCalculateSdpaFwdTolerance, MinimalDimensions)
{
    const auto tol
        = calculateSdpaFwdTolerance<float, float, float>(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1, 1);

    // Should be nonzero but small
    EXPECT_GT(tol, 0.0f);
    EXPECT_LT(tol, 1e-5f) << "D=1, Skv=1 with FP32 should produce very small tolerance";
}

// =================================================================================================
// SdpaFwdOutputToleranceFixture
// =================================================================================================

template <typename T>
class SdpaFwdOutputToleranceFixture : public ::testing::Test
{
};

using SdpaOutputToleranceTypes = ::testing::Types<float, half, bfloat16>;
// Empty third argument required for C++17 compatibility with TYPED_TEST_SUITE macro
TYPED_TEST_SUITE(SdpaFwdOutputToleranceFixture, SdpaOutputToleranceTypes, );

TYPED_TEST(SdpaFwdOutputToleranceFixture, ClosedFormMatchesAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;

    SdpaFwdToleranceParams baseParams;
    baseParams.headDimQk = 64;
    baseParams.effectiveSeqKv = 63.0;
    baseParams.logitSpread = 1.5;
    baseParams.vEffectiveRms = 2.5;
    baseParams.hasFp8SoftmaxQuantization = false;

    const double deltaS = c * 8.0 * u32 * 1.5;
    const double logS = std::log2(64.0);
    const double logSkv = std::log(63.0);
    const double nEff = std::max(1.0, 1.0 + 62.0 * std::exp(-1.5 * std::sqrt(2.0 * logSkv)));
    const double sigmaO = 2.5 / std::sqrt(nEff);
    const double sqrtSEffU32 = std::sqrt(63.0) * u32;
    const double alpha = std::min(1.0, 1.0 / std::sqrt(nEff));

    {
        auto params = baseParams;
        params.kind = SdpaOutputKind::O;
        const auto tol = calculateSdpaFwdOutputTolerance<T>(params);
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sqrtSEffU32 : 0.0);
        const double expectedAtol
            = alpha * deltaS * 2.5 + 4.0 * logS * u32 * 2.5 + c * sqrtSEffU32 * sigmaO + minNormal;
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
    }

    {
        auto params = baseParams;
        params.kind = SdpaOutputKind::STATS;
        const auto tol = calculateSdpaFwdOutputTolerance<T>(params);
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * u32 : 0.0);
        const double expectedAtol = deltaS + 4.0 * logS * u32 + minNormal;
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
    }

    {
        auto params = baseParams;
        params.kind = SdpaOutputKind::MAX;
        const auto tol = calculateSdpaFwdOutputTolerance<T>(params);
        EXPECT_DOUBLE_EQ(tol.rtol, 2.0 * eps);
        EXPECT_NEAR(tol.atol, deltaS + minNormal, 1e-12);
    }

    {
        auto params = baseParams;
        params.kind = SdpaOutputKind::SUM_EXP;
        const auto tol = calculateSdpaFwdOutputTolerance<T>(params);
        const double expectedRtol = 2.0 * eps + c * sqrtSEffU32 + u32;
        const double expectedAtol = (c * sqrtSEffU32 + deltaS) * nEff + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }
}

TYPED_TEST(SdpaFwdOutputToleranceFixture, DiffuseAndPeakedSoftmaxRegimes)
{
    using T = TypeParam;
    SdpaFwdToleranceParams diffuse;
    diffuse.headDimQk = 64;
    diffuse.effectiveSeqKv = 128.0;
    diffuse.logitSpread = 0.2;
    diffuse.vEffectiveRms = 2.0;

    auto peaked = diffuse;
    peaked.logitSpread = 4.0;

    diffuse.kind = SdpaOutputKind::O;
    peaked.kind = SdpaOutputKind::O;
    const auto diffuseO = calculateSdpaFwdOutputTolerance<T>(diffuse);
    const auto peakedO = calculateSdpaFwdOutputTolerance<T>(peaked);
    EXPECT_GT(peakedO.atol, diffuseO.atol);
    EXPECT_DOUBLE_EQ(peakedO.rtol, diffuseO.rtol);

    diffuse.kind = SdpaOutputKind::SUM_EXP;
    peaked.kind = SdpaOutputKind::SUM_EXP;
    const auto diffuseSumExp = calculateSdpaFwdOutputTolerance<T>(diffuse);
    const auto peakedSumExp = calculateSdpaFwdOutputTolerance<T>(peaked);
    EXPECT_LT(peakedSumExp.atol, diffuseSumExp.atol);
    EXPECT_DOUBLE_EQ(peakedSumExp.rtol, diffuseSumExp.rtol);
}

TYPED_TEST(SdpaFwdOutputToleranceFixture, Fp8SoftmaxQuantizationWidensOutputOnly)
{
    using T = TypeParam;
    SdpaFwdToleranceParams withoutQuant;
    withoutQuant.headDimQk = 64;
    withoutQuant.effectiveSeqKv = 64.0;
    withoutQuant.logitSpread = 1.2;
    withoutQuant.vEffectiveRms = 2.4;
    withoutQuant.hasFp8SoftmaxQuantization = false;

    auto withQuant = withoutQuant;
    withQuant.hasFp8SoftmaxQuantization = true;

    withoutQuant.kind = SdpaOutputKind::O;
    withQuant.kind = SdpaOutputKind::O;
    const auto tolWithoutO = calculateSdpaFwdOutputTolerance<T>(withoutQuant);
    const auto tolWithO = calculateSdpaFwdOutputTolerance<T>(withQuant);
    EXPECT_NEAR(tolWithO.atol - tolWithoutO.atol, 0.0625 * 2.4, 1e-12);
    EXPECT_DOUBLE_EQ(tolWithO.rtol, tolWithoutO.rtol);

    for(const auto kind : {SdpaOutputKind::STATS, SdpaOutputKind::MAX, SdpaOutputKind::SUM_EXP})
    {
        withoutQuant.kind = kind;
        withQuant.kind = kind;
        const auto tolWithout = calculateSdpaFwdOutputTolerance<T>(withoutQuant);
        const auto tolWith = calculateSdpaFwdOutputTolerance<T>(withQuant);
        EXPECT_DOUBLE_EQ(tolWith.atol, tolWithout.atol);
        EXPECT_DOUBLE_EQ(tolWith.rtol, tolWithout.rtol);
    }
}

TYPED_TEST(SdpaFwdOutputToleranceFixture, EngineCoefficientsWidenAllKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double u32 = std::ldexp(1.0, -24);
    const double defaultC = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;

    SdpaFwdToleranceParams params;
    params.headDimQk = 64;
    params.effectiveSeqKv = 16.0;
    params.logitSpread = 1.5;
    params.vEffectiveRms = 2.0;

    SdpaToleranceCoefficients sumCoeffs;
    sumCoeffs.summationOrder = 8.0;

    SdpaToleranceCoefficients lamCoeffs;
    lamCoeffs.lambda = 2.0;
    lamCoeffs.lambdaPerQuarticRootK = 3.0;
    lamCoeffs.lambdaMax = 7.0;
    // At effectiveSeqKv = 16, 16^(1/4) = 2 -> lambda = min(2 + 3*2, 7) = 7.0
    constexpr double EXPECTED_LAMBDA = 7.0;

    for(const auto kind :
        {SdpaOutputKind::O, SdpaOutputKind::STATS, SdpaOutputKind::MAX, SdpaOutputKind::SUM_EXP})
    {
        params.kind = kind;
        const auto base = calculateSdpaFwdOutputTolerance<T>(params);
        const auto widerSum = calculateSdpaFwdOutputTolerance<T>(params, sumCoeffs);
        const auto widerLam = calculateSdpaFwdOutputTolerance<T>(params, lamCoeffs);

        EXPECT_GT(widerSum.atol, base.atol);
        EXPECT_GT(widerLam.atol, base.atol);
        EXPECT_DOUBLE_EQ(widerLam.rtol, base.rtol);

        if(kind == SdpaOutputKind::O)
        {
            EXPECT_NEAR(
                widerLam.atol - base.atol, EXPECTED_LAMBDA * eps * params.vEffectiveRms, 1e-12);
        }
        else if(kind == SdpaOutputKind::SUM_EXP)
        {
            const double logSkv = std::log(16.0);
            const double nEff
                = std::max(1.0, 1.0 + 15.0 * std::exp(-1.5 * std::sqrt(2.0 * logSkv)));
            EXPECT_NEAR(widerLam.atol - base.atol, EXPECTED_LAMBDA * eps * nEff, 1e-12);
            EXPECT_NEAR(widerSum.rtol - base.rtol, (8.0 - defaultC) * 4.0 * u32, 1e-15);
        }
        else
        {
            EXPECT_NEAR(widerLam.atol - base.atol, EXPECTED_LAMBDA * eps, 1e-12);
        }
    }
}

// =================================================================================================
// SdpaBwdOutputToleranceFixture
// =================================================================================================

template <typename T>
class SdpaBwdOutputToleranceFixture : public ::testing::Test
{
};

TYPED_TEST_SUITE(SdpaBwdOutputToleranceFixture, SdpaOutputToleranceTypes, );

TYPED_TEST(SdpaBwdOutputToleranceFixture, ClosedFormMatchesAllOutputKinds)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;
    const double cFloat = DEFAULT_FLOAT_SUMMATION_ORDER;

    SdpaBwdToleranceParams baseParams;
    baseParams.seqQ = 64;
    baseParams.seqKv = 63;
    baseParams.headDimQk = 64;
    baseParams.headDimV = 32;
    baseParams.gqaGroupSize = 4;
    baseParams.batchSize = 2;
    baseParams.dBiasBroadcastFactor = 8;
    baseParams.scale = 0.125;
    baseParams.rmsQ = 1.2;
    baseParams.rmsK = 0.9;
    baseParams.rmsV = 1.5;
    baseParams.rmsDo = 2.0;
    baseParams.hasWindowOrCausal = false;

    const double sigmaS = 0.125 * 8.0 * 1.2 * 0.9;
    const double rmsDp = std::sqrt(32.0) * 2.0 * 1.5;
    const double dsCancel = cFloat * std::sqrt(32.0) * u32 * rmsDp;
    const double logSkv = std::log(63.0);
    const double nPeaked = 1.0 + 62.0 * std::exp(-sigmaS * std::sqrt(2.0 * logSkv));
    const double nEffRow = std::max(2.0, nPeaked);
    const double dsSig = std::sqrt(1.0 / nEffRow) * (1.0 - 1.0 / std::max(nEffRow, 2.0)) * rmsDp;

    {
        auto params = baseParams;
        params.kind = SdpaBwdOutputKind::DV;
        const auto tol = calculateSdpaBwdOutputTolerance<T>(params);
        const double colL2 = std::sqrt((64.0 * 4.0) / std::max(1.0, nPeaked));
        const double sig = std::max(colL2, std::sqrt((64.0 * 4.0) / 63.0)) * 2.0;
        const double sk = std::sqrt(64.0 * 4.0) * u32;
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
        const double expectedAtol = c * sk * sig + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto params = baseParams;
        params.kind = SdpaBwdOutputKind::DQ;
        const auto tol = calculateSdpaBwdOutputTolerance<T>(params);
        const double sig = dsSig * 0.9 * 0.125;
        const double cancelAtol = dsCancel * 0.9 * 0.125;
        const double sk = std::sqrt(63.0) * u32;
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
        const double expectedAtol = c * sk * sig + cancelAtol + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto params = baseParams;
        params.kind = SdpaBwdOutputKind::DK;
        const auto tol = calculateSdpaBwdOutputTolerance<T>(params);
        const double colRows = std::max(1.0, 64.0 / std::max(1.0, nEffRow));
        const double sig = std::sqrt(colRows * 4.0) * dsSig * 1.2 * 0.125;
        const double cancelAtol = std::sqrt(64.0 * 4.0) * dsCancel * 1.2 * 0.125;
        const double sk = std::sqrt(64.0 * 4.0) * u32;
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
        const double expectedAtol = c * sk * sig + cancelAtol + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto params = baseParams;
        params.kind = SdpaBwdOutputKind::DBIAS;
        const auto tol = calculateSdpaBwdOutputTolerance<T>(params);
        const double sig = std::sqrt(8.0) * std::max(dsSig, dsCancel);
        const double sk = std::sqrt(8.0) * u32;
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
        const double expectedAtol = c * sk * sig + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }

    {
        auto params = baseParams;
        params.kind = SdpaBwdOutputKind::DSINK;
        const auto tol = calculateSdpaBwdOutputTolerance<T>(params);
        const double kDs = 2.0 * 64.0;
        const double sig = std::sqrt(kDs) * rmsDp / std::max(1.0, nEffRow);
        const double sk = std::sqrt(kDs) * u32;
        const double expectedRtol = 2.0 * eps + (std::is_same_v<T, float> ? c * sk : 0.0);
        const double expectedAtol = c * sk * sig + minNormal;
        EXPECT_NEAR(tol.rtol, expectedRtol, 1e-15);
        EXPECT_NEAR(tol.atol, expectedAtol, 1e-12);
    }
}

TYPED_TEST(SdpaBwdOutputToleranceFixture, CausalAndPeakedRegimesShiftGradients)
{
    using T = TypeParam;
    SdpaBwdToleranceParams diffuse;
    diffuse.seqQ = 64;
    diffuse.seqKv = 64;
    diffuse.headDimQk = 64;
    diffuse.headDimV = 64;
    diffuse.gqaGroupSize = 2;
    diffuse.scale = 0.05;
    diffuse.rmsQ = 1.0;
    diffuse.rmsK = 1.0;
    diffuse.rmsV = 1.5;
    diffuse.rmsDo = 1.5;
    diffuse.hasWindowOrCausal = false;

    auto causal = diffuse;
    causal.hasWindowOrCausal = true;

    auto peaked = diffuse;
    peaked.scale = 1.0;

    diffuse.kind = SdpaBwdOutputKind::DQ;
    causal.kind = SdpaBwdOutputKind::DQ;
    peaked.kind = SdpaBwdOutputKind::DQ;
    EXPECT_GT(calculateSdpaBwdOutputTolerance<T>(causal).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);
    EXPECT_GT(calculateSdpaBwdOutputTolerance<T>(peaked).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);

    diffuse.kind = SdpaBwdOutputKind::DK;
    causal.kind = SdpaBwdOutputKind::DK;
    peaked.kind = SdpaBwdOutputKind::DK;
    EXPECT_GT(calculateSdpaBwdOutputTolerance<T>(causal).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);
    EXPECT_GT(calculateSdpaBwdOutputTolerance<T>(peaked).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);

    diffuse.kind = SdpaBwdOutputKind::DV;
    causal.kind = SdpaBwdOutputKind::DV;
    peaked.kind = SdpaBwdOutputKind::DV;
    EXPECT_LT(calculateSdpaBwdOutputTolerance<T>(causal).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);
    EXPECT_GT(calculateSdpaBwdOutputTolerance<T>(peaked).atol,
              calculateSdpaBwdOutputTolerance<T>(diffuse).atol);
}

TYPED_TEST(SdpaBwdOutputToleranceFixture, SingleKeySeqPreservesCancellationFloor)
{
    using T = TypeParam;
    const auto eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    const double u32 = std::ldexp(1.0, -24);
    const double c = std::is_same_v<T, float> ? DEFAULT_FLOAT_SUMMATION_ORDER : 1.0;

    SdpaBwdToleranceParams params;
    params.seqQ = 32;
    params.seqKv = 1;
    params.headDimQk = 64;
    params.headDimV = 32;
    params.gqaGroupSize = 2;
    params.scale = 0.25;
    params.rmsQ = 1.5;
    params.rmsK = 1.2;
    params.rmsV = 2.0;
    params.rmsDo = 1.8;

    const double rmsDp = std::sqrt(32.0) * 1.8 * 2.0;
    // dP - D cancellation always computes in float even for half / bfloat16 outputs
    const double dsCancel = DEFAULT_FLOAT_SUMMATION_ORDER * std::sqrt(32.0) * u32 * rmsDp;

    params.kind = SdpaBwdOutputKind::DQ;
    const auto tolDq = calculateSdpaBwdOutputTolerance<T>(params);
    const double expectedDqAtol = dsCancel * params.rmsK * params.scale + minNormal;
    EXPECT_NEAR(tolDq.atol, expectedDqAtol, 1e-12);
    EXPECT_GT(tolDq.atol, minNormal);
    EXPECT_NEAR(tolDq.rtol, 2.0 * eps + (std::is_same_v<T, float> ? c * u32 : 0.0), 1e-15);

    params.kind = SdpaBwdOutputKind::DK;
    const auto tolDk = calculateSdpaBwdOutputTolerance<T>(params);
    const double sqrtSqG = std::sqrt(32.0 * 2.0);
    const double expectedDkAtol = sqrtSqG * dsCancel * params.rmsQ * params.scale + minNormal;
    EXPECT_NEAR(tolDk.atol, expectedDkAtol, 1e-12);
    EXPECT_NEAR(
        tolDk.rtol, 2.0 * eps + (std::is_same_v<T, float> ? c * sqrtSqG * u32 : 0.0), 1e-15);

    params.kind = SdpaBwdOutputKind::DV;
    const auto tolDv = calculateSdpaBwdOutputTolerance<T>(params);
    const double expectedDvAtol = c * (sqrtSqG * u32) * (sqrtSqG * params.rmsDo) + minNormal;
    EXPECT_NEAR(tolDv.atol, expectedDvAtol, 1e-12);

    auto zeroV = params;
    zeroV.rmsV = 0.0;
    zeroV.kind = SdpaBwdOutputKind::DQ;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<T>(zeroV).atol, minNormal);
    zeroV.kind = SdpaBwdOutputKind::DK;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<T>(zeroV).atol, minNormal);
}

TYPED_TEST(SdpaBwdOutputToleranceFixture, BroadcastAndBatchScaleBiasAndSink)
{
    using T = TypeParam;
    SdpaBwdToleranceParams biasParams;
    biasParams.kind = SdpaBwdOutputKind::DBIAS;
    biasParams.seqQ = 32;
    biasParams.seqKv = 32;
    biasParams.headDimQk = 64;
    biasParams.headDimV = 64;
    biasParams.rmsQ = 1.0;
    biasParams.rmsK = 1.0;
    biasParams.rmsV = 1.5;
    biasParams.rmsDo = 1.5;

    biasParams.dBiasBroadcastFactor = 1;
    const auto bias1 = calculateSdpaBwdOutputTolerance<T>(biasParams);
    biasParams.dBiasBroadcastFactor = 4;
    const auto bias4 = calculateSdpaBwdOutputTolerance<T>(biasParams);
    biasParams.dBiasBroadcastFactor = 16;
    const auto bias16 = calculateSdpaBwdOutputTolerance<T>(biasParams);
    EXPECT_GT(bias4.atol, bias1.atol);
    EXPECT_GT(bias16.atol, bias4.atol);
    // Without minNormal, atol scales linearly with kDb (= sqrt(kDb) in sig * sqrt(kDb) in sk)
    const auto minNormal = static_cast<double>(std::numeric_limits<T>::min());
    EXPECT_NEAR((bias16.atol - minNormal) / (bias4.atol - minNormal), 4.0, 1e-12);

    auto sinkParams = biasParams;
    sinkParams.kind = SdpaBwdOutputKind::DSINK;
    sinkParams.batchSize = 1;
    sinkParams.seqQ = 16;
    const auto sinkSmall = calculateSdpaBwdOutputTolerance<T>(sinkParams);
    sinkParams.batchSize = 4;
    sinkParams.seqQ = 64;
    const auto sinkLarge = calculateSdpaBwdOutputTolerance<T>(sinkParams);
    EXPECT_GT(sinkLarge.atol, sinkSmall.atol);
    EXPECT_NEAR((sinkLarge.atol - minNormal) / (sinkSmall.atol - minNormal), 16.0, 1e-12);
}

TYPED_TEST(SdpaBwdOutputToleranceFixture, EngineCoefficientsAdjustAllBackwardKinds)
{
    using T = TypeParam;
    SdpaBwdToleranceParams params;
    params.seqQ = 16;
    params.seqKv = 16;
    params.headDimQk = 64;
    params.headDimV = 64;
    params.gqaGroupSize = 2;
    params.batchSize = 2;
    params.dBiasBroadcastFactor = 4;
    params.scale = 0.25;
    params.rmsQ = 1.1;
    params.rmsK = 1.1;
    params.rmsV = 1.5;
    params.rmsDo = 1.5;

    SdpaToleranceCoefficients sumCoeffs;
    sumCoeffs.summationOrder = 8.0;

    SdpaToleranceCoefficients lamCoeffs;
    lamCoeffs.lambda = 2.0;
    lamCoeffs.lambdaPerQuarticRootK = 3.0;
    lamCoeffs.lambdaMax = 10.0;

    for(const auto kind : {SdpaBwdOutputKind::DQ,
                           SdpaBwdOutputKind::DK,
                           SdpaBwdOutputKind::DV,
                           SdpaBwdOutputKind::DBIAS,
                           SdpaBwdOutputKind::DSINK})
    {
        params.kind = kind;
        const auto base = calculateSdpaBwdOutputTolerance<T>(params);
        const auto widerSum = calculateSdpaBwdOutputTolerance<T>(params, sumCoeffs);
        const auto widerLam = calculateSdpaBwdOutputTolerance<T>(params, lamCoeffs);

        EXPECT_GT(widerSum.atol, base.atol);
        EXPECT_GT(widerLam.atol, base.atol);
        EXPECT_DOUBLE_EQ(widerLam.rtol, base.rtol);
        if constexpr(std::is_same_v<T, float>)
        {
            EXPECT_GT(widerSum.rtol, base.rtol);
        }
        else
        {
            EXPECT_DOUBLE_EQ(widerSum.rtol, base.rtol);
        }
    }
}

// =================================================================================================
// TestSdpaOutputToleranceValidation
// =================================================================================================

TEST(TestSdpaOutputToleranceValidation, RejectsInvalidForwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        SdpaFwdToleranceParams bad;
        bad.headDimQk = 0;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(bad), std::invalid_argument);
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<half>(bad), std::invalid_argument);
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<bfloat16>(bad), std::invalid_argument);
    }

    for(const double badSeq : {0.99, 0.0, -1.0, nan, inf, -inf})
    {
        SdpaFwdToleranceParams bad;
        bad.effectiveSeqKv = badSeq;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(bad), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        SdpaFwdToleranceParams badSpread;
        badSpread.logitSpread = badVal;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(badSpread), std::invalid_argument);

        SdpaFwdToleranceParams badRmsV;
        badRmsV.vEffectiveRms = badVal;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(badRmsV), std::invalid_argument);
    }

    SdpaFwdToleranceParams badKind;
    badKind.kind = static_cast<SdpaOutputKind>(255);
    EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(badKind), std::invalid_argument);
}

TEST(TestSdpaOutputToleranceValidation, RejectsInvalidBackwardParams)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    {
        SdpaBwdToleranceParams bad;
        bad.seqQ = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.seqKv = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.headDimQk = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.headDimV = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.gqaGroupSize = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.batchSize = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }
    {
        SdpaBwdToleranceParams bad;
        bad.dBiasBroadcastFactor = 0;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bad), std::invalid_argument);
    }

    for(const double badVal : {-0.1, nan, inf, -inf})
    {
        SdpaBwdToleranceParams badScale;
        badScale.scale = badVal;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badScale), std::invalid_argument);

        SdpaBwdToleranceParams badQ;
        badQ.rmsQ = badVal;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badQ), std::invalid_argument);

        SdpaBwdToleranceParams badK;
        badK.rmsK = badVal;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badK), std::invalid_argument);

        SdpaBwdToleranceParams badV;
        badV.rmsV = badVal;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badV), std::invalid_argument);

        SdpaBwdToleranceParams badDo;
        badDo.rmsDo = badVal;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badDo), std::invalid_argument);
    }

    SdpaBwdToleranceParams badKind;
    badKind.kind = static_cast<SdpaBwdOutputKind>(255);
    EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(badKind), std::invalid_argument);
}

TEST(TestSdpaOutputToleranceValidation, RejectsInvalidCoefficients)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const SdpaFwdToleranceParams fwdParams{};
    const SdpaBwdToleranceParams bwdParams{};

    for(const double badOrder : {0.0, -1.0, nan, inf, -inf})
    {
        SdpaToleranceCoefficients coeffs;
        coeffs.summationOrder = badOrder;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, coeffs),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, coeffs),
                     std::invalid_argument);
    }

    for(const double badLam : {-1.0, nan, inf, -inf})
    {
        SdpaToleranceCoefficients badLambda;
        badLambda.lambda = badLam;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, badLambda),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, badLambda),
                     std::invalid_argument);

        SdpaToleranceCoefficients badPerK;
        badPerK.lambda = 1.0;
        badPerK.lambdaPerQuarticRootK = badLam;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, badPerK),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, badPerK),
                     std::invalid_argument);

        SdpaToleranceCoefficients badMax;
        badMax.lambda = 1.0;
        badMax.lambdaMax = badLam;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, badMax),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, badMax),
                     std::invalid_argument);
    }

    {
        SdpaToleranceCoefficients perKAlone;
        perKAlone.lambdaPerQuarticRootK = 1.0;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, perKAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, perKAlone),
                     std::invalid_argument);

        SdpaToleranceCoefficients maxAlone;
        maxAlone.lambdaMax = 1.0;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, maxAlone),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, maxAlone),
                     std::invalid_argument);

        SdpaToleranceCoefficients maxBelow;
        maxBelow.lambda = 5.0;
        maxBelow.lambdaMax = 4.5;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, maxBelow),
                     std::invalid_argument);
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, maxBelow),
                     std::invalid_argument);
    }
}

TEST(TestSdpaOutputToleranceValidation, ThrowsOnOutputOverflow)
{
    {
        SdpaFwdToleranceParams hugeFwd;
        hugeFwd.headDimQk = 64;
        hugeFwd.effectiveSeqKv = 64.0;
        hugeFwd.vEffectiveRms = 1e12;
        hugeFwd.kind = SdpaOutputKind::O;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<half>(hugeFwd), std::overflow_error);

        hugeFwd.kind = SdpaOutputKind::SUM_EXP;
        hugeFwd.logitSpread = 0.0;
        hugeFwd.vEffectiveRms = 1e12;
        hugeFwd.effectiveSeqKv = 1e12;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<half>(hugeFwd), std::overflow_error);

        hugeFwd.kind = SdpaOutputKind::O;
        hugeFwd.effectiveSeqKv = 64.0;
        hugeFwd.vEffectiveRms = 1e100;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(hugeFwd), std::overflow_error);
    }

    {
        SdpaBwdToleranceParams hugeBwd;
        hugeBwd.seqQ = 64;
        hugeBwd.seqKv = 64;
        hugeBwd.headDimQk = 64;
        hugeBwd.headDimV = 64;
        hugeBwd.rmsDo = 1e12;
        for(const auto kind : {SdpaBwdOutputKind::DV,
                               SdpaBwdOutputKind::DQ,
                               SdpaBwdOutputKind::DK,
                               SdpaBwdOutputKind::DBIAS,
                               SdpaBwdOutputKind::DSINK})
        {
            hugeBwd.kind = kind;
            EXPECT_THROW(calculateSdpaBwdOutputTolerance<half>(hugeBwd), std::overflow_error);
        }

        hugeBwd.kind = SdpaBwdOutputKind::DQ;
        hugeBwd.rmsDo = 1e100;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(hugeBwd), std::overflow_error);
    }

    {
        SdpaToleranceCoefficients hugeSummation;
        hugeSummation.summationOrder = 1e308;

        SdpaFwdToleranceParams fwdParams;
        fwdParams.effectiveSeqKv = static_cast<double>(uint64_t{1} << 50);
        fwdParams.kind = SdpaOutputKind::O;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<float>(fwdParams, hugeSummation),
                     std::overflow_error);

        SdpaBwdToleranceParams bwdParams;
        bwdParams.seqKv = uint64_t{1} << 50;
        bwdParams.kind = SdpaBwdOutputKind::DQ;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(bwdParams, hugeSummation),
                     std::overflow_error);
    }
}

TEST(TestDynamicTolerancesSdpa, BwdPerGradientLambdaOverridesSharedAllowance)
{
    SdpaBwdToleranceParams params;
    params.seqQ = 256;
    params.seqKv = 256;
    params.headDimQk = 128;
    params.headDimV = 128;
    params.gqaGroupSize = 2;
    params.batchSize = 2;
    params.dBiasBroadcastFactor = 4;
    params.scale = 1.0 / std::sqrt(128.0);
    params.rmsQ = 0.58;
    params.rmsK = 0.58;
    params.rmsV = 0.58;
    params.rmsDo = 0.58;

    SdpaBwdToleranceCoefficients shared;
    shared.lambda = 7.5;

    SdpaBwdToleranceCoefficients perGrad;
    perGrad.lambda = 7.5;
    perGrad.dqLambda = 3.5;
    perGrad.dkLambda = 2.0;
    perGrad.dvLambda = 1.4;
    perGrad.dbiasLambda = 1.5;
    perGrad.dsinkLambda = 1.2;

    for(const auto kind : {SdpaBwdOutputKind::DQ,
                           SdpaBwdOutputKind::DK,
                           SdpaBwdOutputKind::DV,
                           SdpaBwdOutputKind::DBIAS,
                           SdpaBwdOutputKind::DSINK})
    {
        params.kind = kind;
        const auto tolShared = calculateSdpaBwdOutputTolerance<bfloat16>(params, shared);
        const auto tolPerGrad = calculateSdpaBwdOutputTolerance<bfloat16>(params, perGrad);
        EXPECT_LT(tolPerGrad.atol, tolShared.atol);
        EXPECT_DOUBLE_EQ(tolPerGrad.rtol, tolShared.rtol);
    }

    // Unspecified per-gradient field falls back to base `lambda`.
    SdpaBwdToleranceCoefficients partial;
    partial.lambda = 6.0;
    partial.dvLambda = 1.5;
    params.kind = SdpaBwdOutputKind::DQ;
    SdpaBwdToleranceCoefficients baseOnly;
    baseOnly.lambda = 6.0;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<bfloat16>(params, partial).atol,
                     calculateSdpaBwdOutputTolerance<bfloat16>(params, baseOnly).atol);

    // Individual per-gradient O(1) overrides match single-lambda baselines without cross-talk.
    const std::array<SdpaBwdOutputKind, 5> allKinds = {SdpaBwdOutputKind::DQ,
                                                       SdpaBwdOutputKind::DK,
                                                       SdpaBwdOutputKind::DV,
                                                       SdpaBwdOutputKind::DBIAS,
                                                       SdpaBwdOutputKind::DSINK};
    const std::array<std::optional<double> SdpaBwdToleranceCoefficients::*, 5> o1Members
        = {&SdpaBwdToleranceCoefficients::dqLambda,
           &SdpaBwdToleranceCoefficients::dkLambda,
           &SdpaBwdToleranceCoefficients::dvLambda,
           &SdpaBwdToleranceCoefficients::dbiasLambda,
           &SdpaBwdToleranceCoefficients::dsinkLambda};
    const std::array<std::optional<double> SdpaBwdToleranceCoefficients::*, 5> refMembers
        = {&SdpaBwdToleranceCoefficients::refDqLambda,
           &SdpaBwdToleranceCoefficients::refDkLambda,
           &SdpaBwdToleranceCoefficients::refDvLambda,
           &SdpaBwdToleranceCoefficients::refDbiasLambda,
           &SdpaBwdToleranceCoefficients::refDsinkLambda};

    for(size_t i = 0; i < allKinds.size(); ++i)
    {
        const double chosenLam = 1.25 + 0.5 * static_cast<double>(i);
        SdpaBwdToleranceCoefficients onlyOne;
        onlyOne.lambda = 9.0;
        onlyOne.*(o1Members[i]) = chosenLam;

        SdpaBwdToleranceCoefficients singleBaseline;
        singleBaseline.lambda = chosenLam;
        SdpaBwdToleranceCoefficients fallbackBaseline;
        fallbackBaseline.lambda = 9.0;

        for(size_t j = 0; j < allKinds.size(); ++j)
        {
            params.kind = allKinds[j];
            const auto actual = calculateSdpaBwdOutputTolerance<bfloat16>(params, onlyOne);
            const auto expected = calculateSdpaBwdOutputTolerance<bfloat16>(
                params, i == j ? singleBaseline : fallbackBaseline);
            EXPECT_DOUBLE_EQ(actual.atol, expected.atol);
        }

        const double chosenRef = 0.4 + 0.1 * static_cast<double>(i);
        SdpaBwdToleranceCoefficients onlyOneRef;
        onlyOneRef.refLambda = 2.0;
        onlyOneRef.*(refMembers[i]) = chosenRef;

        SdpaBwdToleranceCoefficients refSingleBaseline;
        refSingleBaseline.refLambda = chosenRef;
        SdpaBwdToleranceCoefficients refFallbackBaseline;
        refFallbackBaseline.refLambda = 2.0;

        SdpaBwdToleranceParams refParams = params;
        refParams.refMaxAbs = 2.0;
        for(size_t j = 0; j < allKinds.size(); ++j)
        {
            refParams.kind = allKinds[j];
            const auto actual = calculateSdpaBwdOutputTolerance<bfloat16>(refParams, onlyOneRef);
            const auto expected = calculateSdpaBwdOutputTolerance<bfloat16>(
                refParams, i == j ? refSingleBaseline : refFallbackBaseline);
            EXPECT_DOUBLE_EQ(actual.atol, expected.atol);
        }
    }

    // Per-gradient override exceeding base lambdaMax raises effective ceiling to override value.
    SdpaBwdToleranceCoefficients clampedCoeffs;
    clampedCoeffs.lambda = 1.0;
    clampedCoeffs.lambdaMax = 2.0;
    clampedCoeffs.dqLambda = 3.5;
    SdpaBwdToleranceCoefficients exactDq;
    exactDq.lambda = 3.5;
    params.kind = SdpaBwdOutputKind::DQ;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<bfloat16>(params, clampedCoeffs).atol,
                     calculateSdpaBwdOutputTolerance<bfloat16>(params, exactDq).atol);
}

TEST(TestDynamicTolerancesSdpa, BwdHybridTightensAndEnforcesFloorAndCeiling)
{
    SdpaBwdToleranceParams params;
    params.kind = SdpaBwdOutputKind::DV;
    params.seqQ = 512;
    params.seqKv = 512;
    params.headDimQk = 128;
    params.headDimV = 128;
    params.scale = 1.0 / std::sqrt(128.0);
    params.rmsQ = 0.58;
    params.rmsK = 0.58;
    params.rmsV = 0.58;
    params.rmsDo = 0.58;

    const auto floorOnly = calculateSdpaBwdOutputTolerance<bfloat16>(params);

    SdpaBwdToleranceCoefficients coeffs;
    coeffs.dvLambda = 1.4;
    coeffs.refDvLambda = 0.55;
    const auto o1Ceiling = calculateSdpaBwdOutputTolerance<bfloat16>(params, coeffs);
    ASSERT_GT(o1Ceiling.atol, floorOnly.atol);

    // 1. Small reference output tightens atol strictly inside (floorPhys, o1Ceiling).
    params.refMaxAbs = 0.25;
    const auto tightened = calculateSdpaBwdOutputTolerance<bfloat16>(params, coeffs);
    const double expectedTight
        = 0.55 * static_cast<double>(std::numeric_limits<bfloat16>::epsilon()) * 0.25;
    EXPECT_NEAR(tightened.atol, expectedTight, 1e-12);
    EXPECT_GT(tightened.atol, floorOnly.atol);
    EXPECT_LT(tightened.atol, o1Ceiling.atol);

    // 2. Zero / cancelling reference output hits exact physics cancellation floor (never collapses to 0).
    params.refMaxAbs = 0.0;
    const auto zeroRef = calculateSdpaBwdOutputTolerance<bfloat16>(params, coeffs);
    EXPECT_DOUBLE_EQ(zeroRef.atol, floorOnly.atol);

    // 3. Exploding / outlier reference output is hard-capped at the O(1) physics ceiling.
    params.refMaxAbs = 1e4;
    const auto capped = calculateSdpaBwdOutputTolerance<bfloat16>(params, coeffs);
    EXPECT_DOUBLE_EQ(capped.atol, o1Ceiling.atol);

    // 4. Ref-only (no O(1) ceiling lambda) scales freely with max(floorPhys, refLam * eps * M).
    SdpaBwdToleranceCoefficients refOnly;
    refOnly.refLambda = 0.55;
    params.refMaxAbs = 10.0;
    const auto uncapped = calculateSdpaBwdOutputTolerance<bfloat16>(params, refOnly);
    const double expectedUncapped
        = 0.55 * static_cast<double>(std::numeric_limits<bfloat16>::epsilon()) * 10.0;
    EXPECT_NEAR(uncapped.atol, expectedUncapped, 1e-12);

    // 5. No refLambda configured ignores refMaxAbs and matches O(1).
    SdpaBwdToleranceCoefficients o1Only;
    o1Only.dvLambda = 1.4;
    params.refMaxAbs = 0.01;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<bfloat16>(params, o1Only).atol,
                     o1Ceiling.atol);

    // 6. Explicit zero O(1) ceiling clamps hybrid atol to floorPhys instead of widening.
    SdpaBwdToleranceCoefficients explicitZeroCeiling;
    explicitZeroCeiling.dvLambda = 0.0;
    explicitZeroCeiling.refDvLambda = 3.0;
    params.refMaxAbs = 10.0;
    EXPECT_DOUBLE_EQ(calculateSdpaBwdOutputTolerance<bfloat16>(params, explicitZeroCeiling).atol,
                     floorOnly.atol);
}

TEST(TestDynamicTolerancesSdpa, FwdHybridTightensAttentionOutputAndEnforcesFloorCeiling)
{
    SdpaFwdToleranceParams params;
    params.kind = SdpaOutputKind::O;
    params.headDimQk = 128;
    params.effectiveSeqKv = 512.0;
    params.logitSpread = 0.33;
    params.vEffectiveRms = 0.58;

    const auto floorOnly = calculateSdpaFwdOutputTolerance<bfloat16>(params);

    SdpaFwdToleranceCoefficients coeffs;
    coeffs.lambda = 1.0;
    coeffs.refLambda = 0.55;
    const auto o1Ceiling = calculateSdpaFwdOutputTolerance<bfloat16>(params, coeffs);
    ASSERT_GT(o1Ceiling.atol, floorOnly.atol);

    // 0. Explicit lambda = 0.0 O(1) ceiling clamps hybrid atol to floorPhys instead of widening.
    {
        SdpaFwdToleranceCoefficients zeroCeiling;
        zeroCeiling.lambda = 0.0;
        zeroCeiling.refLambda = 3.0;
        SdpaFwdToleranceParams zeroParams = params;
        zeroParams.refMaxAbs = 10.0;
        EXPECT_DOUBLE_EQ(calculateSdpaFwdOutputTolerance<bfloat16>(zeroParams, zeroCeiling).atol,
                         floorOnly.atol);
    }

    // 1. Small reference output tightens O's atol strictly inside (floorPhys, o1Ceiling).
    params.refMaxAbs = 0.15;
    const auto tightened = calculateSdpaFwdOutputTolerance<bfloat16>(params, coeffs);
    const double expectedTight
        = 0.55 * static_cast<double>(std::numeric_limits<bfloat16>::epsilon()) * 0.15;
    EXPECT_NEAR(tightened.atol, expectedTight, 1e-12);
    EXPECT_GT(tightened.atol, floorOnly.atol);
    EXPECT_LT(tightened.atol, o1Ceiling.atol);
    EXPECT_DOUBLE_EQ(tightened.rtol, o1Ceiling.rtol);

    // 2. Zero reference output stays at the exact physics floor (never collapses to 0).
    params.refMaxAbs = 0.0;
    EXPECT_DOUBLE_EQ(calculateSdpaFwdOutputTolerance<bfloat16>(params, coeffs).atol,
                     floorOnly.atol);

    // 3. Outlier reference output is hard-capped at the O(1) physics ceiling.
    params.refMaxAbs = 1e4;
    EXPECT_DOUBLE_EQ(calculateSdpaFwdOutputTolerance<bfloat16>(params, coeffs).atol,
                     o1Ceiling.atol);

    // 4. Ref-only (no O(1) lambda) scales freely with max(floorPhys, refLambda * eps * M).
    SdpaFwdToleranceCoefficients refOnly;
    refOnly.refLambda = 0.55;
    params.refMaxAbs = 10.0;
    const double expectedUncapped
        = 0.55 * static_cast<double>(std::numeric_limits<bfloat16>::epsilon()) * 10.0;
    EXPECT_NEAR(
        calculateSdpaFwdOutputTolerance<bfloat16>(params, refOnly).atol, expectedUncapped, 1e-12);

    // 5. STATS, MAX, and SUM_EXP ignore refLambda and refMaxAbs (pure O(1) physics).
    EXPECT_TRUE(coeffs.hasRefLambdaFor(SdpaOutputKind::O));
    for(const auto nonO : {SdpaOutputKind::STATS, SdpaOutputKind::MAX, SdpaOutputKind::SUM_EXP})
    {
        EXPECT_FALSE(coeffs.hasRefLambdaFor(nonO));
        SdpaFwdToleranceParams other = params;
        other.kind = nonO;
        other.refMaxAbs = 0.01;
        SdpaFwdToleranceParams withoutRef = other;
        withoutRef.refMaxAbs.reset();
        EXPECT_DOUBLE_EQ(calculateSdpaFwdOutputTolerance<float>(other, coeffs).atol,
                         calculateSdpaFwdOutputTolerance<float>(withoutRef, coeffs).atol);
    }
}

TEST(TestDynamicTolerancesSdpa, FwdRejectsInvalidRefMaxAbsAndRefLambda)
{
    SdpaFwdToleranceParams params;
    params.kind = SdpaOutputKind::O;

    for(const double bad :
        {-0.5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        params.refMaxAbs = bad;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<bfloat16>(params), std::invalid_argument);
        params.refMaxAbs.reset();

        SdpaFwdToleranceCoefficients badCoeffs;
        badCoeffs.refLambda = bad;
        EXPECT_THROW(calculateSdpaFwdOutputTolerance<bfloat16>(params, badCoeffs),
                     std::invalid_argument);
    }
}

TEST(TestDynamicTolerancesSdpa, BwdRejectsInvalidRefMaxAbsAndPerGradientCoefficients)
{
    SdpaBwdToleranceParams params;
    params.kind = SdpaBwdOutputKind::DQ;

    params.refMaxAbs = -1.0;
    EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(params), std::invalid_argument);
    params.refMaxAbs = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(params), std::invalid_argument);
    params.refMaxAbs = std::numeric_limits<double>::infinity();
    EXPECT_THROW(calculateSdpaBwdOutputTolerance<float>(params), std::invalid_argument);
    params.refMaxAbs.reset();

    for(const double bad :
        {-0.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        SdpaBwdToleranceCoefficients c1;
        c1.dqLambda = bad;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<bfloat16>(params, c1), std::invalid_argument);

        SdpaBwdToleranceCoefficients c2;
        c2.refDqLambda = bad;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<bfloat16>(params, c2), std::invalid_argument);

        SdpaBwdToleranceCoefficients c3;
        c3.dsinkLambda = bad;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<bfloat16>(params, c3), std::invalid_argument);

        SdpaBwdToleranceCoefficients c4;
        c4.refDsinkLambda = bad;
        EXPECT_THROW(calculateSdpaBwdOutputTolerance<bfloat16>(params, c4), std::invalid_argument);
    }
}
