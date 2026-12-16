// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Helpers.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMiopenRmsValidation.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <limits>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::helpers;
using namespace hipdnn_data_sdk::types;

TEST(TestCpuFpReferenceMiopenRmsValidation, NegativeToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceMiopenRmsValidation<float> refValidation(-1e-5f),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceMiopenRmsValidation, NaNToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceMiopenRmsValidation<float> refValidation(
                     std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceMiopenRmsValidation, InfToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceMiopenRmsValidation<float> refValidation(
                     std::numeric_limits<float>::infinity()),
                 std::invalid_argument);
}

// Test MIOpen-specific RMS calculation behavior
TEST(TestCpuFpReferenceMiopenRmsValidation, MiopenRmsCalculation)
{
    // Test that RMS error is calculated correctly
    const CpuFpReferenceMiopenRmsValidation<double> refValidation(0.1);

    Tensor<double> tensor1({4});
    Tensor<double> tensor2({4});

    // Set up test data
    tensor1.setHostValue(1.0, 0);
    tensor1.setHostValue(2.0, 1);
    tensor1.setHostValue(3.0, 2);
    tensor1.setHostValue(4.0, 3);

    tensor2.setHostValue(1.1, 0);
    tensor2.setHostValue(2.1, 1);
    tensor2.setHostValue(3.1, 2);
    tensor2.setHostValue(4.1, 3);

    // Expected RMS calculation:
    // Square differences: 0.01, 0.01, 0.01, 0.01
    // Sum of square differences: 0.04
    // sqrt(0.04) = 0.2
    // Max magnitude in either buffer: 4.1
    // Element count: 4
    // Relative RMS error = 0.2 / (sqrt(4) * 4.1) = 0.2 / (2 * 4.1) = 0.0244

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2)); // 0.0244 < 0.1

    // Now with tighter tolerance it should fail
    const CpuFpReferenceMiopenRmsValidation<double> refValidationTight(0.02);
    EXPECT_FALSE(refValidationTight.allClose(tensor1, tensor2)); // 0.0244 > 0.02
}

// ============================================================================
// ITensor allClose Tests - Basic Usage
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensorBfp16, BasicUsage)
{
    const CpuFpReferenceMiopenRmsValidation<bfloat16> validator;

    Tensor<bfloat16> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0_bf);

    Tensor<bfloat16> tensor2({2, 3, 4});
    tensor2.fillWithValue(1.0_bf);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp16, BasicUsage)
{
    const CpuFpReferenceMiopenRmsValidation<half> validator;

    Tensor<half> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0_h);

    Tensor<half> tensor2({2, 3, 4});
    tensor2.fillWithValue(1.0_h);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp32, BasicUsage)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({2, 3, 4});
    tensor2.fillWithValue(1.0f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp64, BasicUsage)
{
    const CpuFpReferenceMiopenRmsValidation<double> validator;

    Tensor<double> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0);

    Tensor<double> tensor2({2, 3, 4});
    tensor2.fillWithValue(1.0);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

// ============================================================================
// ITensor allClose Tests - Non-Matching Values
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensorBfp16, NotComparable)
{
    const CpuFpReferenceMiopenRmsValidation<bfloat16> validator;

    Tensor<bfloat16> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0_bf);

    Tensor<bfloat16> tensor2({2, 3, 4});
    tensor2.fillWithValue(2.0_bf);

    EXPECT_FALSE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp16, NotComparable)
{
    const CpuFpReferenceMiopenRmsValidation<half> validator;

    Tensor<half> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0_h);

    Tensor<half> tensor2({2, 3, 4});
    tensor2.fillWithValue(2.0_h);

    EXPECT_FALSE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp32, NotComparable)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({2, 3, 4});
    tensor2.fillWithValue(2.0f);

    EXPECT_FALSE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensorFp64, NotComparable)
{
    const CpuFpReferenceMiopenRmsValidation<double> validator;

    Tensor<double> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0);

    Tensor<double> tensor2({2, 3, 4});
    tensor2.fillWithValue(2.0);

    EXPECT_FALSE(validator.allClose(tensor1, tensor2));
}

// ============================================================================
// ITensor allClose Tests - Different Layouts
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, NchwLayout)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4, 5}, TensorLayout::NCHW);
    tensor1.fillWithValue(1.5f);

    Tensor<float> tensor2({2, 3, 4, 5}, TensorLayout::NCHW);
    tensor2.fillWithValue(1.5f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, NhwcLayout)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4, 5}, TensorLayout::NHWC);
    tensor1.fillWithValue(1.5f);

    Tensor<float> tensor2({2, 3, 4, 5}, TensorLayout::NHWC);
    tensor2.fillWithValue(1.5f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, DifferentLayoutsSameLogicalValues)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    // Create two tensors with different layouts but same logical values
    Tensor<float> tensorNchw({2, 3, 4, 5}, TensorLayout::NCHW);
    Tensor<float> tensorNhwc({2, 3, 4, 5}, TensorLayout::NHWC);

    // Fill both with same pattern of values
    for(int n = 0; n < 2; ++n)
    {
        for(int c = 0; c < 3; ++c)
        {
            for(int h = 0; h < 4; ++h)
            {
                for(int w = 0; w < 5; ++w)
                {
                    const auto value = static_cast<float>((n * 60) + (c * 20) + (h * 5) + w);
                    tensorNchw.setHostValue(value, n, c, h, w);
                    tensorNhwc.setHostValue(value, n, c, h, w);
                }
            }
        }
    }

    EXPECT_TRUE(validator.allClose(tensorNchw, tensorNhwc));
}

// ============================================================================
// ITensor allClose Tests - Different Dimensions
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, OneDimensional)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({100});
    tensor1.fillWithValue(2.5f);

    Tensor<float> tensor2({100});
    tensor2.fillWithValue(2.5f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, ThreeDimensional)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({3, 4, 5});
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({3, 4, 5});
    tensor2.fillWithValue(1.0f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, FourDimensional)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4, 5});
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({2, 3, 4, 5});
    tensor2.fillWithValue(1.0f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, FiveDimensional)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 2, 3, 4, 5}, TensorLayout::NCDHW);
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({2, 2, 3, 4, 5}, TensorLayout::NCDHW);
    tensor2.fillWithValue(1.0f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

// ============================================================================
// ITensor allClose Tests - Edge Cases
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, DifferentSizeTensors)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({2, 3, 4});
    tensor1.fillWithValue(1.0f);

    Tensor<float> tensor2({2, 3, 5});
    tensor2.fillWithValue(1.0f);

    EXPECT_FALSE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, SparseTensor)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    // Create sparse tensors with custom strides
    const std::vector<int64_t> dims = {2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    // Fill with same pattern
    for(int i = 0; i < 2; ++i)
    {
        for(int j = 0; j < 2; ++j)
        {
            for(int k = 0; k < 2; ++k)
            {
                const auto value = static_cast<float>((i * 4) + (j * 2) + k);
                tensor1.setHostValue(value, i, j, k);
                tensor2.setHostValue(value, i, j, k);
            }
        }
    }

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, SingleElement)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({1});
    tensor1.fillWithValue(42.0f);

    Tensor<float> tensor2({1});
    tensor2.fillWithValue(42.0f);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

// ============================================================================
// ITensor allClose Tests - Tolerance Tests
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, ToleranceComparison)
{
    const CpuFpReferenceMiopenRmsValidation<double> validatorLowTolerance(1e-7);
    const CpuFpReferenceMiopenRmsValidation<double> validatorHighTolerance(1e-3);

    Tensor<double> tensor1({10, 10});
    Tensor<double> tensor2({10, 10});

    tensor1.fillWithValue(1.0);
    tensor2.fillWithValue(1.0001);

    // High tolerance should pass
    EXPECT_TRUE(validatorHighTolerance.allClose(tensor1, tensor2));

    // Low tolerance should fail
    EXPECT_FALSE(validatorLowTolerance.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, DefaultTolerance)
{
    const CpuFpReferenceMiopenRmsValidation<float> validator;

    Tensor<float> tensor1({1});
    Tensor<float> tensor2({1});

    tensor1.setHostValue(1.0f, 0);
    tensor2.setHostValue(1.0f + std::numeric_limits<float>::epsilon(), 0);

    EXPECT_TRUE(validator.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceMiopenRmsValidationITensor, TensorSameElementCountDifferentDims)
{
    const CpuFpReferenceMiopenRmsValidation<float> refValidation;

    Tensor<float> tensor1({2, 50}); // 100 elements
    Tensor<float> tensor2({10, 10}); // 100 elements
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    // Should return false because dimensions don't match
    // even though element counts are the same
    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

/* ======== NaN/Inf detection tests (TYPED_TEST across fp types) ======== */

template <typename T>
class CpuFpReferenceMiopenRmsValidationNanInf : public ::testing::Test
{
};

using RmsFpValidationTypes = ::testing::Types<float, double, half, bfloat16>;
TYPED_TEST_SUITE(CpuFpReferenceMiopenRmsValidationNanInf, RmsFpValidationTypes, );

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenReferenceHasNaN)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenImplementationHasNaN)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor2.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenBothHaveNaN)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillWithSentinelValue();
    tensor2.fillWithSentinelValue();

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenReferenceHasInf)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenImplementationHasNegativeInf)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, FailsWhenBothHaveInf)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationNanInf, PassesForFiniteValues)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

/* ======== Ragged comparison tests (TYPED_TEST across fp types) ======== */

template <typename T>
class CpuFpReferenceMiopenRmsValidationRagged : public ::testing::Test
{
};

using RaggedRmsFpValidationTypes = ::testing::Types<float, half, bfloat16>;
TYPED_TEST_SUITE(CpuFpReferenceMiopenRmsValidationRagged, RaggedRmsFpValidationTypes, );

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, PassesForIdenticalTensors)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, SkipsInBlockNaNReference)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);
    reference.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 1, 1, 2, 1);
    implementation.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, FailsForInBlockDifference)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);
    implementation.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

// Batch 0 holds the only 8 compared elements, one of which differs by 1.0 from a 1.0
// reference: the relative RMS error is 1 / (2 * sqrt(8)) ~= 0.177 over the compared
// elements, but would be 1 / (2 * sqrt(20)) ~= 0.112 if the NaN-skipped batch 1 counted.
TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, RmsCountsOnlyComparedElements)
{
    auto reference = createRaggedSdpaTensor<TypeParam>(1.0f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(1.0f);
    iterateAlongDimensions(RAGGED_SDPA_DIMS, [&](const std::vector<int64_t>& indices) {
        if(indices[0] == 1 && indices[2] < 3)
        {
            reference.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), indices);
        }
    });
    implementation.setHostValue(TypeParam(2.0f), 0, 1, 1, 1);

    EXPECT_FALSE(CpuFpReferenceMiopenRmsValidation<TypeParam>(TypeParam(0.15f))
                     .allClose(reference, implementation));
    EXPECT_TRUE(CpuFpReferenceMiopenRmsValidation<TypeParam>(TypeParam(0.2f))
                    .allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, FailsWhenEveryReferenceValueIsNaN)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    auto reference = createRaggedSdpaTensor<TypeParam>(std::numeric_limits<float>::quiet_NaN());
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, FailsForMismatchedRaggedLayouts)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f, {0, 3, 5});

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceMiopenRmsValidationRagged, FailsForRaggedAgainstDense)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> refValidation(TypeParam(1.0f));
    auto ragged = createRaggedSdpaTensor<TypeParam>(0.5f);
    Tensor<TypeParam> dense(RAGGED_SDPA_DIMS);
    dense.fillTensorWithValue(0.5f);

    EXPECT_FALSE(refValidation.allClose(ragged, dense));
    EXPECT_FALSE(refValidation.allClose(dense, ragged));
}

// ============================================================================
// FP8 RMS Validation with Unrounded Float Tolerance
// ============================================================================

TEST(TestCpuFpReferenceMiopenRmsValidationEightBit, FactoryPreservesUnroundedFloatTolerance)
{
    using DT = hipdnn_flatbuffers_sdk::data_objects::DataType;

    // 13 elements of 1.0 except one element at 1.125 (both exact in all 4 FP8 formats).
    // Relative RMS = 0.125 / (sqrt(13) * 1.125) ~= 0.030817.
    // A 0.0305f threshold quantizes up to 0.03125 in FP8, which would falsely pass;
    // preserving the unrounded float threshold rejects 0.0305f and accepts 0.0310f.
    const auto check = [](DT dataType, auto tag) {
        using Fp8 = decltype(tag);
        Tensor<Fp8> ref({13});
        Tensor<Fp8> impl({13});
        ref.fillWithValue(Fp8(1.0f));
        impl.fillWithValue(Fp8(1.0f));
        impl.setHostValue(Fp8(1.125f), 0);

        EXPECT_FALSE(createRmsValidator(dataType, 0.0305f)->allClose(ref, impl));
        EXPECT_TRUE(createRmsValidator(dataType, 0.0310f)->allClose(ref, impl));
    };

    check(DT::FP8_E4M3, fp8_e4m3{});
    check(DT::FP8_E4M3_FNUZ, fp8_e4m3_fnuz{});
    check(DT::FP8_E5M2, fp8_e5m2{});
    check(DT::FP8_E5M2_FNUZ, fp8_e5m2_fnuz{});
}
