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

/* ======== Non-finite mask tests (TYPED_TEST across fp types) ======== */

namespace
{
template <typename T>
CpuFpReferenceMiopenRmsValidation<T>
    makeMaskedRmsValidation(float tolerance,
                            std::optional<uint64_t> unwrittenSentinelBits = std::nullopt)
{
    return CpuFpReferenceMiopenRmsValidation<T>(T(tolerance),
                                                NonFiniteMask::matching(unwrittenSentinelBits));
}
} // namespace

template <typename T>
class CpuFpReferenceMiopenRmsValidationNonFiniteMask : public ::testing::Test
{
};

TYPED_TEST_SUITE(CpuFpReferenceMiopenRmsValidationNonFiniteMask, RmsFpValidationTypes, );

// Bug caught: a mask that never matches NaN or Inf, or one that changes the default (NaN and
// Inf must keep failing when the mask is off).
TYPED_TEST(CpuFpReferenceMiopenRmsValidationNonFiniteMask, MatchedNonFinitePositionsPass)
{
    const CpuFpReferenceMiopenRmsValidation<TypeParam> strictValidation(TypeParam(1.0f));
    const auto maskedValidation = makeMaskedRmsValidation<TypeParam>(0.01f);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> reference(dims);
    Tensor<TypeParam> implementation(dims);
    reference.fillTensorWithValue(1.0f);
    implementation.fillTensorWithValue(1.0f);
    for(auto* tensor : {&reference, &implementation})
    {
        tensor->setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);
        tensor->setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 1);
        tensor->setHostValue(-std::numeric_limits<TypeParam>::infinity(), 1, 0);
    }

    EXPECT_FALSE(strictValidation.allClose(reference, implementation));
    EXPECT_TRUE(maskedValidation.allClose(reference, implementation));
}

// Bug caught: a non-finite position accepted against anything but its own kind. The tolerance
// is 1.0 so that only the non-finite rule can produce the failure.
TYPED_TEST(CpuFpReferenceMiopenRmsValidationNonFiniteMask, NonFiniteDisagreementFails)
{
    const auto maskedValidation = makeMaskedRmsValidation<TypeParam>(1.0f);
    const std::vector<int64_t> dims = {2, 2};
    const TypeParam nanValue = std::numeric_limits<TypeParam>::quiet_NaN();
    const TypeParam infValue = std::numeric_limits<TypeParam>::infinity();
    const auto one = static_cast<TypeParam>(1.0f);

    const std::vector<std::pair<TypeParam, TypeParam>> disagreements = {{nanValue, one},
                                                                        {one, nanValue},
                                                                        {infValue, one},
                                                                        {one, -infValue},
                                                                        {infValue, -infValue},
                                                                        {nanValue, infValue},
                                                                        {-infValue, nanValue}};
    for(const auto& [referenceValue, implementationValue] : disagreements)
    {
        Tensor<TypeParam> reference(dims);
        Tensor<TypeParam> implementation(dims);
        reference.fillTensorWithValue(1.0f);
        implementation.fillTensorWithValue(1.0f);
        reference.setHostValue(referenceValue, 0, 0);
        implementation.setHostValue(implementationValue, 0, 0);

        EXPECT_FALSE(maskedValidation.allClose(reference, implementation))
            << "reference " << static_cast<float>(referenceValue) << ", implementation "
            << static_cast<float>(implementationValue);
    }
}

// Bug caught: the RMS normalizer counting or magnitude-scaling matched non-finite positions.
// Eight elements, six of them matched non-finite, two finite: reference {1, 1}, implementation
// {1, 0.5}. The RMS is over the finite elements only:
//   sqrt(0.25) / (sqrt(2) * 1) = 0.3536.
// Counting all eight elements would give 0.1768 and pass at 0.3; letting an infinity into the
// magnitude would give 0 and pass at any tolerance. The real error must fail at 0.3 and pass
// at 0.4.
TYPED_TEST(CpuFpReferenceMiopenRmsValidationNonFiniteMask,
           FiniteErrorIsMeasuredOverFiniteElementsOnly)
{
    const std::vector<int64_t> dims = {2, 4};

    Tensor<TypeParam> reference(dims);
    Tensor<TypeParam> implementation(dims);
    reference.fillTensorWithValue(1.0f);
    implementation.fillTensorWithValue(1.0f);
    for(auto* tensor : {&reference, &implementation})
    {
        tensor->setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);
        tensor->setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 1);
        tensor->setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 2);
        tensor->setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 3);
        tensor->setHostValue(std::numeric_limits<TypeParam>::infinity(), 1, 0);
        tensor->setHostValue(-std::numeric_limits<TypeParam>::infinity(), 1, 1);
    }
    implementation.setHostValue(TypeParam(0.5f), 1, 3);

    EXPECT_FALSE(makeMaskedRmsValidation<TypeParam>(0.3f).allClose(reference, implementation));
    EXPECT_TRUE(makeMaskedRmsValidation<TypeParam>(0.4f).allClose(reference, implementation));
}

// Bug caught: the mask changing the RMS of an all-finite tensor. It must equal the mask-off
// value (see MiopenRmsCalculation: 0.0244).
TEST(TestCpuFpReferenceMiopenRmsValidationNonFiniteMask, FiniteOnlyResultMatchesMaskOff)
{
    Tensor<double> reference({4});
    Tensor<double> implementation({4});
    for(int64_t i = 0; i < 4; ++i)
    {
        reference.setHostValue(static_cast<double>(i + 1), i);
        implementation.setHostValue(static_cast<double>(i + 1) + 0.1, i);
    }

    EXPECT_TRUE(makeMaskedRmsValidation<double>(0.1f).allClose(reference, implementation));
    EXPECT_FALSE(makeMaskedRmsValidation<double>(0.02f).allClose(reference, implementation));
}

// Bug caught: a vacuous pass. A reference with no finite element has nothing graded.
TYPED_TEST(CpuFpReferenceMiopenRmsValidationNonFiniteMask, ReferenceWithNoFiniteElementFails)
{
    const auto maskedValidation = makeMaskedRmsValidation<TypeParam>(1.0f);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> reference(dims);
    Tensor<TypeParam> implementation(dims);
    reference.fillTensorWithValue(std::numeric_limits<float>::quiet_NaN());
    implementation.fillTensorWithValue(std::numeric_limits<float>::quiet_NaN());
    EXPECT_FALSE(maskedValidation.allClose(reference, implementation));

    reference.fillTensorWithValue(std::numeric_limits<float>::infinity());
    implementation.fillTensorWithValue(std::numeric_limits<float>::infinity());
    EXPECT_FALSE(maskedValidation.allClose(reference, implementation));

    // One finite element, matched, is enough to grade.
    reference.setHostValue(TypeParam(1.0f), 1, 1);
    implementation.setHostValue(TypeParam(1.0f), 1, 1);
    EXPECT_TRUE(maskedValidation.allClose(reference, implementation));
}

// Bug caught: an unwritten output element (still holding the harness fill) passing as
// "NaN matches NaN". The sentinel bit pattern fails, an ordinary NaN passes, and with no
// sentinel configured the validator cannot tell them apart.
TYPED_TEST(CpuFpReferenceMiopenRmsValidationNonFiniteMask, SentinelBitPatternInImplementationFails)
{
    const auto sentinelBits = payloadNanSentinelBits<TypeParam>();
    ASSERT_TRUE(sentinelBits.has_value());
    const auto detectingValidation = makeMaskedRmsValidation<TypeParam>(1.0f, sentinelBits);
    const auto blindValidation = makeMaskedRmsValidation<TypeParam>(1.0f);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> reference(dims);
    Tensor<TypeParam> implementation(dims);
    reference.fillTensorWithValue(1.0f);
    implementation.fillTensorWithValue(1.0f);
    reference.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);

    implementation.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);
    EXPECT_TRUE(detectingValidation.allClose(reference, implementation));

    implementation.setHostValue(payloadNanSentinelValue<TypeParam>(), 0, 0);
    EXPECT_FALSE(detectingValidation.allClose(reference, implementation));
    EXPECT_TRUE(blindValidation.allClose(reference, implementation));
}

// Bug caught: the factory dropping the mask or the sentinel on the way to the validator, and
// the default factory changing behavior.
TEST(TestCpuFpReferenceMiopenRmsValidationNonFiniteMask, FactoryBuildsTheMaskedComparison)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto strictValidation = createRmsValidator(DataType::FLOAT, 0.01f);
    const auto maskedValidation = createRmsMatchingNonFiniteValidator(
        DataType::FLOAT, 0.01f, payloadNanSentinelBits(DataType::FLOAT));
    const std::vector<int64_t> dims = {2, 2};

    Tensor<float> reference(dims);
    Tensor<float> implementation(dims);
    reference.fillTensorWithValue(1.0f);
    implementation.fillTensorWithValue(1.0f);
    reference.setHostValue(std::numeric_limits<float>::quiet_NaN(), 0, 0);
    implementation.setHostValue(std::numeric_limits<float>::quiet_NaN(), 0, 0);

    EXPECT_FALSE(strictValidation->allClose(reference, implementation));
    EXPECT_TRUE(maskedValidation->allClose(reference, implementation));

    implementation.setHostValue(payloadNanSentinelValue<float>(), 0, 0);
    EXPECT_FALSE(maskedValidation->allClose(reference, implementation));
}

// Bug caught: unsupported data types silently accepted when the mask is requested, and a
// sentinel wider than the element type (which can never match) silently disabling detection.
TEST(TestCpuFpReferenceMiopenRmsValidationNonFiniteMask, FactoryRejectsUnsupportedRequests)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    EXPECT_THROW(createRmsMatchingNonFiniteValidator(DataType::INT32, 0.01f), std::runtime_error);
    EXPECT_THROW(createRmsMatchingNonFiniteValidator(
                     DataType::HALF, 0.01f, payloadNanSentinelBits<double>()),
                 std::invalid_argument);
}
