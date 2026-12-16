// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Helpers.hpp"

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TensorDiff.hpp>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using hipdnn_data_sdk::helpers::createRaggedSdpaTensor;
using hipdnn_data_sdk::helpers::RAGGED_SDPA_DIMS;

// =================================================================================================
// computeTensorDiff
// =================================================================================================

TEST(TestComputeTensorDiff, IdenticalTensorsHaveNoMismatches)
{
    const std::vector<int64_t> dims = {4, 4};
    Tensor<float> ref(dims);
    ref.fillTensorWithRandomValues(-1.0f, 1.0f);

    Tensor<float> impl(dims);
    TensorView<float> refView(ref);
    const TensorView<float> implView(impl);
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        impl.setHostValue(refView.getHostValue(indices), indices);
    });

    const auto summary = computeTensorDiff<float>(ref, impl, 1e-5f, 1e-5f);

    EXPECT_EQ(summary.totalElements, 16u);
    EXPECT_EQ(summary.mismatchCount, 0u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 0.0);
    EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 0.0);
    EXPECT_TRUE(summary.worstMismatches.empty());
}

TEST(TestComputeTensorDiff, DetectsSingleMismatch)
{
    const std::vector<int64_t> dims = {2, 3};
    Tensor<float> ref(dims);
    Tensor<float> impl(dims);

    // Fill both with zeros
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        ref.setHostValue(0.0f, indices);
        impl.setHostValue(0.0f, indices);
    });

    // Introduce a single difference
    ref.setHostValue(1.0f, std::vector<int64_t>{1, 2});
    impl.setHostValue(2.0f, std::vector<int64_t>{1, 2});

    auto summary = computeTensorDiff<float>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 6u);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 1.0);
    EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 1.0);
    ASSERT_EQ(summary.maxDiffIndices.size(), 2u);
    EXPECT_EQ(summary.maxDiffIndices[0], 1);
    EXPECT_EQ(summary.maxDiffIndices[1], 2);
    ASSERT_EQ(summary.worstMismatches.size(), 1u);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].refValue, 1.0);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].implValue, 2.0);
}

TEST(TestComputeTensorDiff, MismatchesWithinToleranceAreIgnored)
{
    const std::vector<int64_t> dims = {2, 2};
    Tensor<float> ref(dims);
    Tensor<float> impl(dims);

    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        ref.setHostValue(1.0f, indices);
        impl.setHostValue(1.0f, indices);
    });

    // Introduce a small difference (0.001) within tolerance
    impl.setHostValue(1.001f, std::vector<int64_t>{0, 0});

    const auto summary = computeTensorDiff<float>(ref, impl, 0.01f, 0.0f);

    EXPECT_EQ(summary.mismatchCount, 0u);
}

TEST(TestComputeTensorDiff, ShapeMismatchReturnsEmptySummary)
{
    Tensor<float> ref({2, 3});
    Tensor<float> impl({3, 2});

    const auto summary = computeTensorDiff<float>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 0u);
    EXPECT_EQ(summary.mismatchCount, 0u);
    EXPECT_TRUE(summary.worstMismatches.empty());
}

TEST(TestComputeTensorDiff, WorstMismatchesCappedAtMaxMismatches)
{
    const std::vector<int64_t> dims = {10};
    Tensor<float> ref(dims);
    Tensor<float> impl(dims);

    // Every element differs
    for(int64_t i = 0; i < 10; ++i)
    {
        ref.setHostValue(0.0f, std::vector<int64_t>{i});
        impl.setHostValue(static_cast<float>(i + 1), std::vector<int64_t>{i});
    }

    const size_t maxMismatches = 3;
    auto summary = computeTensorDiff<float>(ref, impl, 0.0f, 0.0f, maxMismatches);

    EXPECT_EQ(summary.mismatchCount, 10u);
    ASSERT_EQ(summary.worstMismatches.size(), maxMismatches);

    // Must retain the largest 3 diffs (10, 9, 8), sorted descending
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].absDiff, 10.0);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[1].absDiff, 9.0);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[2].absDiff, 8.0);
}

TEST(TestComputeTensorDiff, ZeroMaxMismatchesSuppressesEntries)
{
    const std::vector<int64_t> dims = {4};
    Tensor<float> ref(dims);
    Tensor<float> impl(dims);

    for(int64_t i = 0; i < 4; ++i)
    {
        ref.setHostValue(0.0f, std::vector<int64_t>{i});
        impl.setHostValue(1.0f, std::vector<int64_t>{i});
    }

    const auto summary = computeTensorDiff<float>(ref, impl, 0.0f, 0.0f, 0);

    EXPECT_EQ(summary.mismatchCount, 4u);
    EXPECT_TRUE(summary.worstMismatches.empty());
    EXPECT_GT(summary.maxAbsDiff, 0.0);
}

TEST(TestComputeTensorDiff, DoubleCountsMismatchesAboveFloatRange)
{
    const double aboveFloatMax = 1e39;
    Tensor<double> ref({5});
    Tensor<double> impl({5});

    ref.setHostValue(1e300, 0);
    impl.setHostValue(1e301, 0);
    ref.setHostValue(1e300, 1);
    impl.setHostValue(-1e300, 1);
    ref.setHostValue(aboveFloatMax, 2);
    impl.setHostValue(2.0 * aboveFloatMax, 2);
    ref.setHostValue(aboveFloatMax, 3);
    impl.setHostValue(1.0, 3);
    ref.setHostValue(1e300, 4);
    impl.setHostValue(1e300 * (1.0 + 5e-7), 4);

    const float atol = 0.0f;
    const float rtol = 1e-6f;
    const auto summary = computeTensorDiff<double>(ref, impl, atol, rtol);

    EXPECT_EQ(summary.totalElements, 5u);
    EXPECT_EQ(summary.mismatchCount, 4u);

    const CpuFpReferenceValidation<double> validator(atol, rtol);
    EXPECT_FALSE(validator.allClose(ref, impl));
}

TEST(TestComputeTensorDiff, DoubleCountsTheSameMismatchesAsTheValidator)
{
    Tensor<double> ref({2});
    Tensor<double> impl({2});
    ref.setHostValue(1.0, 0);
    impl.setHostValue(1.0 + 1e-13, 0);
    ref.setHostValue(1.0, 1);
    impl.setHostValue(1.0 + 1e-9, 1);

    const float atol = 1e-12f;
    const float rtol = 0.0f;
    const auto summary = computeTensorDiff<double>(ref, impl, atol, rtol);

    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1}));

    const CpuFpReferenceValidation<double> validator(atol, rtol);
    EXPECT_FALSE(validator.allClose(ref, impl));

    impl.setHostValue(1.0 + 1e-13, 1);
    EXPECT_EQ(computeTensorDiff<double>(ref, impl, atol, rtol).mismatchCount, 0u);
    EXPECT_TRUE(validator.allClose(ref, impl));
}

TEST(TestComputeTensorDiff, DoubleReportsValuesAboveFloatRange)
{
    Tensor<double> ref({1});
    Tensor<double> impl({1});
    ref.setHostValue(1e300, 0);
    impl.setHostValue(1e301, 0);

    auto summary = computeTensorDiff<double>(ref, impl, 0.0f, 1e-6f);

    ASSERT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 9e300);
    EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 9e300);
    ASSERT_EQ(summary.worstMismatches.size(), 1u);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].absDiff, 9e300);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].refValue, 1e300);
    EXPECT_DOUBLE_EQ(summary.worstMismatches[0].implValue, 1e301);
}

TEST(TestComputeTensorDiff, RelativeToleranceScalesWithTheReference)
{
    Tensor<float> ref({1});
    Tensor<float> impl({1});

    ref.setHostValue(1.0f, 0);
    impl.setHostValue(2.0f, 0);
    EXPECT_EQ(computeTensorDiff<float>(ref, impl, 0.0f, 0.6f).mismatchCount, 1u);

    ref.setHostValue(2.0f, 0);
    impl.setHostValue(1.0f, 0);
    EXPECT_EQ(computeTensorDiff<float>(ref, impl, 0.0f, 0.6f).mismatchCount, 0u);
}

// =================================================================================================
// printTensorDiffSummary
// =================================================================================================

TEST(TestPrintTensorDiffSummary, OutputContainsExpectedFields)
{
    TensorDiffSummary summary{};
    summary.totalElements = 100;
    summary.mismatchCount = 5;
    summary.maxAbsDiff = 0.01;
    summary.meanAbsDiff = 0.005;
    summary.maxDiffIndices = {1, 2, 3};
    summary.worstMismatches = {{{1, 2, 3}, 1.0, 1.01, 0.01}};

    std::ostringstream oss;
    printTensorDiffSummary(oss, "testTensor", summary);
    const std::string output = oss.str();

    EXPECT_NE(output.find("testTensor"), std::string::npos);
    EXPECT_NE(output.find("Total elements: 100"), std::string::npos);
    EXPECT_NE(output.find("Mismatched:     5"), std::string::npos);
    EXPECT_NE(output.find("Worst mismatches:"), std::string::npos);
}

TEST(TestPrintTensorDiffSummary, NoMismatchesOmitsWorstSection)
{
    TensorDiffSummary summary{};
    summary.totalElements = 50;
    summary.mismatchCount = 0;
    summary.maxAbsDiff = 0.0;
    summary.meanAbsDiff = 0.0;

    std::ostringstream oss;
    printTensorDiffSummary(oss, "clean", summary);
    const std::string output = oss.str();

    EXPECT_EQ(output.find("Worst mismatches:"), std::string::npos);
}

// =================================================================================================
// validateAndReport
// =================================================================================================

TEST(TestValidateAndReport, PassingValidationPrintsSuccessful)
{
    const std::vector<int64_t> dims = {3, 3};
    Tensor<float> ref(dims);
    ref.fillTensorWithRandomValues(-1.0f, 1.0f);

    Tensor<float> impl(dims);
    TensorView<float> refView(ref);
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        impl.setHostValue(refView.getHostValue(indices), indices);
    });

    const CpuFpReferenceValidation<float> validator(1e-5f, 1e-5f);

    std::ostringstream oss;
    const bool result = validateAndReport<float>(oss, "y", validator, ref, impl, 1e-5f, 1e-5f);

    EXPECT_TRUE(result);
    EXPECT_NE(oss.str().find("successful"), std::string::npos);
}

TEST(TestValidateAndReport, FailingValidationPrintsDiff)
{
    const std::vector<int64_t> dims = {3, 3};
    Tensor<float> ref(dims);
    Tensor<float> impl(dims);

    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        ref.setHostValue(0.0f, indices);
        impl.setHostValue(0.0f, indices);
    });

    ref.setHostValue(0.0f, std::vector<int64_t>{1, 1});
    impl.setHostValue(100.0f, std::vector<int64_t>{1, 1});

    const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);

    std::ostringstream oss;
    const bool result = validateAndReport<float>(oss, "output", validator, ref, impl, 0.0f, 0.0f);

    EXPECT_FALSE(result);
    const std::string output = oss.str();
    EXPECT_NE(output.find("failed"), std::string::npos);
    EXPECT_NE(output.find("Tensor diff"), std::string::npos);
}

TEST(TestValidateAndReport, ShapeMismatchPrintsShapeError)
{
    Tensor<float> ref({2, 3});
    Tensor<float> impl({3, 2});

    const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);

    std::ostringstream oss;
    const bool result = validateAndReport<float>(oss, "x", validator, ref, impl, 0.0f, 0.0f);

    EXPECT_FALSE(result);
    EXPECT_NE(oss.str().find("shape mismatch"), std::string::npos);
}

// =================================================================================================
// Ragged tensors
// =================================================================================================

template <typename T>
class RaggedTensorDiff : public ::testing::Test
{
};

using RaggedTensorDiffTypes
    = ::testing::Types<float, hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::bfloat16>;
TYPED_TEST_SUITE(RaggedTensorDiff, RaggedTensorDiffTypes, );

TYPED_TEST(RaggedTensorDiff, IdenticalTensorsCountInBlockElements)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f);

    const auto summary = computeTensorDiff<TypeParam>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 20u);
    EXPECT_EQ(summary.mismatchCount, 0u);
}

TYPED_TEST(RaggedTensorDiff, InBlockNaNReferenceIsExcluded)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f);
    ref.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 1, 1, 2, 1);
    impl.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    const auto summary = computeTensorDiff<TypeParam>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 19u);
    EXPECT_EQ(summary.mismatchCount, 0u);
}

TYPED_TEST(RaggedTensorDiff, ReportsInBlockDifference)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f);
    impl.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    const auto summary = computeTensorDiff<TypeParam>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 20u);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 1.5);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1, 1, 2, 1}));
}

TEST(TestRaggedTensorDiffDouble, InBlockReferenceAboveFloatRangeIsCompared)
{
    auto ref = createRaggedSdpaTensor<double>(0.5f);
    auto impl = createRaggedSdpaTensor<double>(0.5f);
    ref.setHostValue(1e300, 1, 1, 2, 1);
    impl.setHostValue(1e301, 1, 1, 2, 1);

    const auto summary = computeTensorDiff<double>(ref, impl, 0.0f, 1e-6f);

    EXPECT_EQ(summary.totalElements, 20u);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 9e300);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1, 1, 2, 1}));
}

TYPED_TEST(RaggedTensorDiff, MismatchedLayoutsReturnEmptySummary)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f, {0, 3, 5});

    const auto summary = computeTensorDiff<TypeParam>(ref, impl, 0.0f, 0.0f);

    EXPECT_EQ(summary.totalElements, 0u);
    EXPECT_EQ(summary.mismatchCount, 0u);
}

TYPED_TEST(RaggedTensorDiff, ValidateAndReportPrintsLayoutMismatch)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f, {0, 3, 5});
    const CpuFpReferenceValidation<TypeParam> validator;

    std::ostringstream oss;
    const bool result = validateAndReport<TypeParam>(oss, "o", validator, ref, impl, 0.0f, 0.0f);

    EXPECT_FALSE(result);
    EXPECT_NE(oss.str().find("ragged layout mismatch"), std::string::npos) << oss.str();
}

// Same lengths at a different origin is a layout mismatch, and the report names origins and
// lengths.
TYPED_TEST(RaggedTensorDiff, ValidateAndReportPrintsOriginsAndLengths)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto impl = createRaggedSdpaTensor<TypeParam>(0.5f, {1, 3, 6});
    ASSERT_EQ(ref.raggedIterationInfo()->lengths, impl.raggedIterationInfo()->lengths);
    const CpuFpReferenceValidation<TypeParam> validator;

    std::ostringstream oss;
    const bool result = validateAndReport<TypeParam>(oss, "o", validator, ref, impl, 0.0f, 0.0f);

    EXPECT_FALSE(result);
    const std::string output = oss.str();
    EXPECT_NE(output.find("ragged layout mismatch"), std::string::npos) << output;
    EXPECT_NE(output.find("origins"), std::string::npos) << output;
    EXPECT_NE(output.find("lengths"), std::string::npos) << output;
}

TYPED_TEST(RaggedTensorDiff, ValidateAndReportPrintsLayoutMismatchAgainstDense)
{
    auto ref = createRaggedSdpaTensor<TypeParam>(0.5f);
    Tensor<TypeParam> impl(RAGGED_SDPA_DIMS);
    impl.fillTensorWithValue(0.5f);
    const CpuFpReferenceValidation<TypeParam> validator;

    std::ostringstream oss;
    const bool result = validateAndReport<TypeParam>(oss, "o", validator, ref, impl, 0.0f, 0.0f);

    EXPECT_FALSE(result);
    const std::string output = oss.str();
    EXPECT_NE(output.find("ragged layout mismatch"), std::string::npos) << output;
    EXPECT_NE(output.find("implementation dense"), std::string::npos) << output;
}

// =================================================================================================
// Packed sub-byte, MX scale, FP8, and integer/bool types
// =================================================================================================

TEST(TestComputeTensorDiff, PackedFourBitDetectsMismatches)
{
    using hipdnn_data_sdk::types::fp4_e2m1;
    const std::vector<int64_t> dims = {2, 3};
    const std::vector<int64_t> strides = {3, 1};
    PackedFp4Tensor ref(dims, strides);
    PackedFp4Tensor same(dims, strides);
    Tensor<fp4_e2m1> diff(dims);

    ref.fillTensorWithRandomValues(-4.0f, 4.0f, 17);
    same.fillTensorWithRandomValues(-4.0f, 4.0f, 17);
    diff.fillTensorWithRandomValues(-4.0f, 4.0f, 17);

    EXPECT_EQ(computeTensorDiff<fp4_e2m1>(ref, same, 0.0f, 0.0f).mismatchCount, 0u);
    EXPECT_EQ(computeTensorDiff<fp4_e2m1>(ref, diff, 0.0f, 0.0f).mismatchCount, 0u);

    Tensor<fp4_e2m1> refFixed(dims);
    refFixed.fillTensorWithValue(1.0f);
    PackedFp4Tensor packedFixed(dims, strides);
    packedFixed.fillTensorWithValue(1.0f);
    refFixed.setHostValue(fp4_e2m1(4.0f), std::vector<int64_t>{1, 1});

    const auto summary = computeTensorDiff<fp4_e2m1>(refFixed, packedFixed, 0.0f, 0.0f);
    EXPECT_EQ(summary.totalElements, 6u);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 3.0);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1, 1}));
}

TEST(TestComputeTensorDiff, PackedFourBitNonRowMajorMatchesUnpacked)
{
    using hipdnn_data_sdk::types::fp4_e2m1;
    const std::vector<int64_t> dims = {2, 2, 3};
    const std::vector<int64_t> nhwcStrides = {6, 1, 2};
    PackedFp4Tensor packed(dims, nhwcStrides);

    packed.fillTensorWithRandomValues(-4.0f, 4.0f, 99);
    // Use same strides so random draws match coordinate-for-coordinate
    Tensor<fp4_e2m1> unpackedSameStrides(dims, nhwcStrides);
    unpackedSameStrides.fillTensorWithRandomValues(-4.0f, 4.0f, 99);

    EXPECT_EQ(computeTensorDiff<fp4_e2m1>(packed, unpackedSameStrides, 0.0f, 0.0f).mismatchCount,
              0u);
}

TEST(TestComputeTensorDiff, PackedSixBitFirstFormatDetectsMismatches)
{
    using hipdnn_data_sdk::types::fp6_e2m3;
    const std::vector<int64_t> dims = {2, 5};
    const std::vector<int64_t> strides = {5, 1};
    PackedFp6Tensor<fp6_e2m3> packed(dims, strides);
    Tensor<fp6_e2m3> unpacked(dims);
    packed.fillTensorWithValue(1.5f);
    unpacked.fillTensorWithValue(1.5f);

    EXPECT_EQ(computeTensorDiff<fp6_e2m3>(packed, unpacked, 0.0f, 0.0f).mismatchCount, 0u);

    unpacked.setHostValue(fp6_e2m3(3.5f), std::vector<int64_t>{1, 3});
    const auto summary = computeTensorDiff<fp6_e2m3>(packed, unpacked, 0.0f, 0.0f);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 2.0);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1, 3}));
}

TEST(TestComputeTensorDiff, PackedSixBitSecondFormatDetectsMismatches)
{
    using hipdnn_data_sdk::types::fp6_e3m2;
    const std::vector<int64_t> dims = {2, 5};
    const std::vector<int64_t> strides = {5, 1};
    PackedFp6Tensor<fp6_e3m2> packed(dims, strides);
    Tensor<fp6_e3m2> unpacked(dims);
    packed.fillTensorWithValue(2.0f);
    unpacked.fillTensorWithValue(2.0f);

    EXPECT_EQ(computeTensorDiff<fp6_e3m2>(packed, unpacked, 0.0f, 0.0f).mismatchCount, 0u);

    unpacked.setHostValue(fp6_e3m2(6.0f), std::vector<int64_t>{0, 4});
    const auto summary = computeTensorDiff<fp6_e3m2>(packed, unpacked, 0.0f, 0.0f);
    EXPECT_EQ(summary.mismatchCount, 1u);
    EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 4.0);
    EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{0, 4}));
}

TEST(TestComputeTensorDiff, EightBitAndScaleAndIntegralTypesDetectMismatches)
{
    using hipdnn_data_sdk::types::fp8_e4m3;
    using hipdnn_data_sdk::types::fp8_e8m0;

    {
        Tensor<fp8_e4m3> ref({3});
        Tensor<fp8_e4m3> actual({3});
        ref.fillTensorWithValue(1.0f);
        actual.fillTensorWithValue(1.0f);
        actual.setHostValue(fp8_e4m3(2.0f), 1);
        const auto s = computeTensorDiff<fp8_e4m3>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(s.mismatchCount, 1u);
        EXPECT_DOUBLE_EQ(s.maxAbsDiff, 1.0);
    }
    {
        Tensor<fp8_e8m0> ref({3});
        Tensor<fp8_e8m0> actual({3});
        ref.fillTensorWithValue(1.0f);
        actual.fillTensorWithValue(1.0f);
        actual.setHostValue(fp8_e8m0(4.0f), 2);
        const auto s = computeTensorDiff<fp8_e8m0>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(s.mismatchCount, 1u);
        EXPECT_DOUBLE_EQ(s.maxAbsDiff, 3.0);
    }
    {
        Tensor<int64_t> ref({3});
        Tensor<int64_t> actual({3});
        ref.fillTensorWithValue(10);
        actual.fillTensorWithValue(10);
        actual.setHostValue(42, 0);
        const auto s = computeTensorDiff<int64_t>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(s.mismatchCount, 1u);
        EXPECT_DOUBLE_EQ(s.maxAbsDiff, 32.0);
    }
    {
        Tensor<bool> ref({3});
        Tensor<bool> actual({3});
        ref.fillTensorWithValue(0.0f);
        actual.fillTensorWithValue(0.0f);
        actual.setHostValue(true, 2);
        const auto s = computeTensorDiff<bool>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(s.mismatchCount, 1u);
        EXPECT_DOUBLE_EQ(s.maxAbsDiff, 1.0);
    }
}

TEST(TestComputeTensorDiff, SixtyFourBitSignedExactDiffDetectsSingleUnitMismatch)
{
    {
        Tensor<int64_t> ref({2});
        Tensor<int64_t> actual({2});
        ref.setHostValue(9007199254740992LL, 0);
        actual.setHostValue(9007199254740992LL, 0);
        ref.setHostValue(9007199254740992LL, 1);
        actual.setHostValue(9007199254740993LL, 1);

        const auto summary = computeTensorDiff<int64_t>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(summary.mismatchCount, 1u);
        EXPECT_DOUBLE_EQ(summary.maxAbsDiff, 1.0);
        EXPECT_EQ(summary.maxDiffIndices, (std::vector<int64_t>{1}));
    }

    {
        Tensor<int64_t> ref({1});
        Tensor<int64_t> actual({1});
        ref.setHostValue(std::numeric_limits<int64_t>::min(), 0);
        actual.setHostValue(std::numeric_limits<int64_t>::max(), 0);

        const auto summary = computeTensorDiff<int64_t>(ref, actual, 0.0f, 0.0f);
        EXPECT_EQ(summary.mismatchCount, 1u);
        EXPECT_GT(summary.maxAbsDiff, 0.0);
    }
}

TEST(TestComputeTensorDiff, NonFiniteValuesAndMatchingInfinitiesHandledCleanly)
{
    const float posInf = std::numeric_limits<float>::infinity();
    const float negInf = -std::numeric_limits<float>::infinity();
    const float qNan = std::numeric_limits<float>::quiet_NaN();

    // NaN against finite or NaN is always a mismatch even with positive rtol.
    {
        Tensor<float> ref({2});
        Tensor<float> actual({2});
        ref.setHostValue(1.0f, 0);
        actual.setHostValue(qNan, 0);
        ref.setHostValue(qNan, 1);
        actual.setHostValue(qNan, 1);

        const auto summary
            = computeTensorDiff<float>(ref, actual, 0.0f, 1.0f, 5, MatchingInfinities::ACCEPTED);
        EXPECT_EQ(summary.mismatchCount, 2u);
        EXPECT_TRUE(std::isnan(summary.maxAbsDiff));
        EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 0.0);
    }

    // Finite-vs-Inf and opposite-signed Inf fail regardless of rtol or MatchingInfinities.
    {
        Tensor<float> ref({2});
        Tensor<float> actual({2});
        ref.setHostValue(1.0f, 0);
        actual.setHostValue(posInf, 0);
        ref.setHostValue(posInf, 1);
        actual.setHostValue(negInf, 1);

        const auto summary
            = computeTensorDiff<float>(ref, actual, 0.0f, 1.0f, 5, MatchingInfinities::ACCEPTED);
        EXPECT_EQ(summary.mismatchCount, 2u);
        EXPECT_TRUE(std::isinf(summary.maxAbsDiff));
        EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 0.0);
    }

    // Same-signed infinities fail under REJECTED and pass under ACCEPTED.
    {
        Tensor<float> ref({2});
        Tensor<float> actual({2});
        ref.setHostValue(posInf, 0);
        actual.setHostValue(posInf, 0);
        ref.setHostValue(negInf, 1);
        actual.setHostValue(negInf, 1);

        const auto rejected
            = computeTensorDiff<float>(ref, actual, 0.0f, 0.0f, 5, MatchingInfinities::REJECTED);
        EXPECT_EQ(rejected.mismatchCount, 2u);

        const auto accepted
            = computeTensorDiff<float>(ref, actual, 0.0f, 0.0f, 5, MatchingInfinities::ACCEPTED);
        EXPECT_EQ(accepted.mismatchCount, 0u);
    }

    // Finite and non-finite mismatches coexisting: meanAbsDiff averages finite diffs only,
    // and severity ranks NaN > +Inf > finite.
    {
        Tensor<float> ref({3});
        Tensor<float> actual({3});
        ref.setHostValue(0.0f, 0);
        actual.setHostValue(2.0f, 0);
        ref.setHostValue(1.0f, 1);
        actual.setHostValue(posInf, 1);
        ref.setHostValue(1.0f, 2);
        actual.setHostValue(qNan, 2);

        const auto summary
            = computeTensorDiff<float>(ref, actual, 0.0f, 0.0f, 5, MatchingInfinities::REJECTED);
        EXPECT_EQ(summary.mismatchCount, 3u);
        EXPECT_TRUE(std::isnan(summary.maxAbsDiff));
        EXPECT_TRUE(std::isfinite(summary.meanAbsDiff));
        EXPECT_DOUBLE_EQ(summary.meanAbsDiff, 2.0);
        ASSERT_EQ(summary.worstMismatches.size(), 3u);
        EXPECT_TRUE(std::isnan(summary.worstMismatches[0].absDiff));
        EXPECT_TRUE(std::isinf(summary.worstMismatches[1].absDiff));
        EXPECT_DOUBLE_EQ(summary.worstMismatches[2].absDiff, 2.0);
    }
}

TEST(TestComputeTensorDiff, WorstMismatchesEvictsSmallerFiniteDiffsForNonFinite)
{
    const float posInf = std::numeric_limits<float>::infinity();
    const float qNan = std::numeric_limits<float>::quiet_NaN();

    Tensor<float> ref({6});
    Tensor<float> actual({6});

    ref.setHostValue(0.0f, 0);
    actual.setHostValue(1.0f, 0);
    ref.setHostValue(0.0f, 1);
    actual.setHostValue(5.0f, 1);
    ref.setHostValue(0.0f, 2);
    actual.setHostValue(2.0f, 2);
    ref.setHostValue(0.0f, 3);
    actual.setHostValue(3.0f, 3);
    ref.setHostValue(1.0f, 4);
    actual.setHostValue(posInf, 4);
    ref.setHostValue(1.0f, 5);
    actual.setHostValue(qNan, 5);

    const auto summary
        = computeTensorDiff<float>(ref, actual, 0.0f, 0.0f, 3, MatchingInfinities::REJECTED);

    EXPECT_EQ(summary.mismatchCount, 6u);
    ASSERT_EQ(summary.worstMismatches.size(), 3u);
    EXPECT_TRUE(std::isnan(summary.worstMismatches[0].absDiff));
    EXPECT_TRUE(std::isinf(summary.worstMismatches[1].absDiff));
    EXPECT_DOUBLE_EQ(summary.worstMismatches[2].absDiff, 5.0);
}

TEST(TestComputeTensorDiff, SixtyFourBitSignedToleranceBoundaries)
{
    // Negative threshold rejects even equal values.
    {
        Tensor<int64_t> ref({2});
        Tensor<int64_t> actual({2});
        ref.setHostValue(42LL, 0);
        actual.setHostValue(42LL, 0);
        ref.setHostValue(-7LL, 1);
        actual.setHostValue(-7LL, 1);

        const auto summary = computeTensorDiff<int64_t>(ref, actual, -1.0f, 0.0f);
        EXPECT_EQ(summary.mismatchCount, 2u);
    }

    // Threshold >= 2^64 accepts even INT64_MIN vs INT64_MAX.
    {
        Tensor<int64_t> ref({1});
        Tensor<int64_t> actual({1});
        ref.setHostValue(std::numeric_limits<int64_t>::min(), 0);
        actual.setHostValue(std::numeric_limits<int64_t>::max(), 0);

        const auto summary = computeTensorDiff<int64_t>(ref, actual, 1e20f, 0.0f);
        EXPECT_EQ(summary.mismatchCount, 0u);
    }
}
