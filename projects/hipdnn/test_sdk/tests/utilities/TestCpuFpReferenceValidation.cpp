// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "Helpers.hpp"

#include <cmath>
#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::helpers;
using namespace hipdnn_data_sdk::types;
using hipdnn_test_sdk::detail::safeTestTypeCast;

namespace
{
template <typename T>
void makeTensorsEqual(T& tensor1, T& tensor2)
{
    iterateAlongDimensions(tensor1.dims(), [&](const std::vector<int64_t>& indices) {
        tensor2.setHostValue(tensor1.getHostValue(indices), indices);
    });
}

template <typename T>
float validationEpsilon()
{
    return static_cast<float>(std::numeric_limits<T>::epsilon());
}

bool fp64AllClose(double reference,
                  double implementation,
                  float absoluteTolerance,
                  float relativeTolerance)
{
    const CpuFpReferenceValidation<double> refValidation(absoluteTolerance, relativeTolerance);
    Tensor<double> referenceTensor({1});
    Tensor<double> implementationTensor({1});
    referenceTensor.setHostValue(reference, 0);
    implementationTensor.setHostValue(implementation, 0);
    return refValidation.allClose(referenceTensor, implementationTensor);
}
} // namespace

/* ======== CpuFpReferenceValidation tests ======== */

TEST(TestCpuFpReferenceValidation, NegativeToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceValidation<float> refValidation(-1e-5f),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceValidation, NaNToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceValidation<float> refValidation(
                     std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceValidation, InfToleranceThrows)
{
    EXPECT_THROW(const CpuFpReferenceValidation<float> refValidation(
                     0.0f, std::numeric_limits<float>::infinity()),
                 std::invalid_argument);
}

TEST(TestCpuFpReferenceValidationFp32, BasicTensorUsage)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<float> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-1.0f, 1.0f);
    Tensor<float> tensor2(dims);
    makeTensorsEqual<Tensor<float>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp32, TensorsToleranceDifferent)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<float> tensor1(dims);
    Tensor<float> tensor2(dims);
    tensor1.fillTensorWithRandomValues(-1.0f, 1.0f);
    makeTensorsEqual<Tensor<float>>(tensor1, tensor2);
    const std::vector<int64_t> indices
        = {2, 5}; //index 25 because strides are [10, 1] so 10*2 + 1*5 = 25
    tensor2.setHostValue(1000, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

// Additional BasicTensorUsage tests for other data types
TEST(TestCpuFpReferenceValidationBfp16, BasicTensorUsage)
{
    const CpuFpReferenceValidation<bfloat16> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<bfloat16> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-1.0f, 1.0f);
    Tensor<bfloat16> tensor2(dims);
    makeTensorsEqual<Tensor<bfloat16>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp16, BasicTensorUsage)
{
    const CpuFpReferenceValidation<half> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<half> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-1.0f, 1.0f);
    Tensor<half> tensor2(dims);
    makeTensorsEqual<Tensor<half>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp64, BasicTensorUsage)
{
    const CpuFpReferenceValidation<double> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<double> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-1.0, 1.0);
    Tensor<double> tensor2(dims);
    makeTensorsEqual<Tensor<double>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

// TensorNotComparable tests
TEST(TestCpuFpReferenceValidationBfp16, TensorNotComparable)
{
    const CpuFpReferenceValidation<bfloat16> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<bfloat16> tensor1(dims);
    Tensor<bfloat16> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(2.0f);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp16, TensorNotComparable)
{
    const CpuFpReferenceValidation<half> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<half> tensor1(dims);
    Tensor<half> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(2.0f);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp32, TensorNotComparable)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<float> tensor1(dims);
    Tensor<float> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(2.0f);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp64, TensorNotComparable)
{
    const CpuFpReferenceValidation<double> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<double> tensor1(dims);
    Tensor<double> tensor2(dims);
    tensor1.fillTensorWithValue(1.0);
    tensor2.fillTensorWithValue(2.0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

// Tolerance tests
TEST(TestCpuFpReferenceValidation, TensorToleranceComparison)
{
    const CpuFpReferenceValidation<double> refValidationLowTolerance(1e-7f, 1e-7f);
    const CpuFpReferenceValidation<double> refValidationHighTolerance(1e-5f, 1e-5f);
    const std::vector<int64_t> dims = {10, 10};

    Tensor<double> tensor1(dims);
    Tensor<double> tensor2(dims);
    tensor1.fillTensorWithValue(1.0);
    tensor2.fillTensorWithValue(1.000001f);

    EXPECT_TRUE(refValidationHighTolerance.allClose(tensor1, tensor2));
    EXPECT_FALSE(refValidationLowTolerance.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, TensorDefaultTolerance)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {1};

    Tensor<float> tensor1(dims);
    Tensor<float> tensor2(dims);
    tensor1.setHostValue(1.0f, 0);
    tensor2.setHostValue(1.0f + std::numeric_limits<float>::epsilon(), 0);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

// Edge case: different element counts
TEST(TestCpuFpReferenceValidation, TensorDifferentElementCounts)
{
    const CpuFpReferenceValidation<float> refValidation;

    Tensor<float> tensor1({10, 10});
    Tensor<float> tensor2({5, 5});
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationStrided, StridedTensorEqual)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    // Fill with same values
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value = static_cast<float>((indices[0] * 1000) + (indices[1] * 100)
                                              + (indices[2] * 10) + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorNotEqual)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    // Fill tensor1
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value = static_cast<float>((indices[0] * 1000) + (indices[1] * 100)
                                              + (indices[2] * 10) + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    // Change one element in tensor2
    const std::vector<int64_t> indices = {1, 1, 1, 1};
    tensor2.setHostValue(9999.0f, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorAllZeros)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    tensor1.fillTensorWithValue(0.0f);
    tensor2.fillTensorWithValue(0.0f);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorDifferentStrides)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides1 = {2, 4, 8, 16};
    const std::vector<int64_t> strides2 = {8, 4, 2, 1}; // Different stride order

    Tensor<float> tensor1(dims, strides1);
    Tensor<float> tensor2(dims, strides2);

    // Set same logical values despite different memory layouts
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value = static_cast<float>(indices[0] + indices[1] + indices[2] + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorWithTolerance)
{
    const float customTolerance = 1e-5f;
    const CpuFpReferenceValidation<float> refValidation(customTolerance, customTolerance);
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const float value = 1.0f;
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value + 5e-6f, indices); // Within tolerance
    });

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorFirstElementDiffers)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    // Change first element
    const std::vector<int64_t> indices = {0, 0, 0, 0};
    tensor2.setHostValue(2.0f, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, StridedTensorLastElementDiffers)
{
    const CpuFpReferenceValidation<float> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<float> tensor1(dims, strides);
    Tensor<float> tensor2(dims, strides);

    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    // Change last element
    const std::vector<int64_t> indices = {1, 1, 1, 1};
    tensor2.setHostValue(2.0f, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidation, TensorSameElementCountDifferentDims)
{
    const CpuFpReferenceValidation<float> refValidation;

    Tensor<float> tensor1({2, 50}); // 100 elements
    Tensor<float> tensor2({10, 10}); // 100 elements
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    // Should return false because dimensions don't match
    // even though element counts are the same
    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationFp64, FailsForOrderOfMagnitudeErrorNear1e300)
{
    EXPECT_TRUE(fp64AllClose(1e300, 1e300 * (1.0 + 5e-7), 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(1e300, 1e301, 0.0f, 1e-6f));
}

TEST(TestCpuFpReferenceValidationFp64, FailsForSignFlipNear1e300)
{
    EXPECT_TRUE(fp64AllClose(1e300, 1e300 * (1.0 - 5e-7), 0.0f, 1e-6f));
    EXPECT_TRUE(fp64AllClose(-1e300, -1e300 * (1.0 + 5e-7), 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(1e300, -1e300, 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(-1e300, 1e300, 0.0f, 1e-6f));
}

TEST(TestCpuFpReferenceValidationFp64, FailsForDifferingValuesAboveFloatMax)
{
    const double aboveFloatMax = 1e39;
    ASSERT_GT(aboveFloatMax, static_cast<double>(std::numeric_limits<float>::max()));

    EXPECT_TRUE(fp64AllClose(aboveFloatMax, aboveFloatMax, 0.0f, 0.0f));
    EXPECT_FALSE(fp64AllClose(aboveFloatMax,
                              std::nextafter(aboveFloatMax, std::numeric_limits<double>::max()),
                              0.0f,
                              0.0f));

    EXPECT_TRUE(fp64AllClose(aboveFloatMax, aboveFloatMax * (1.0 + 5e-7), 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(aboveFloatMax, 2.0 * aboveFloatMax, 0.0f, 1e-6f));
}

TEST(TestCpuFpReferenceValidationFp64, FailsForWrongValueAgainstReferenceAboveFloatMax)
{
    const double aboveFloatMax = 1e39;

    EXPECT_TRUE(fp64AllClose(aboveFloatMax, aboveFloatMax * (1.0 - 5e-7), 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(aboveFloatMax, 1.0, 0.0f, 1e-6f));
    EXPECT_FALSE(fp64AllClose(-aboveFloatMax, 0.0, 0.0f, 1e-6f));
}

TEST(TestCpuFpReferenceValidationFp64, FailsForDriftBelowFloatResolution)
{
    EXPECT_TRUE(fp64AllClose(1.0, 1.0 + 1e-13, 1e-12f, 0.0f));
    EXPECT_FALSE(fp64AllClose(1.0, 1.0 + 1e-9, 1e-12f, 0.0f));
}

TEST(TestCpuFpReferenceValidation, RelativeToleranceScalesWithTheReference)
{
    const CpuFpReferenceValidation<float> refValidation(0.0f, 0.6f);
    Tensor<float> reference({1});
    Tensor<float> implementation({1});

    reference.setHostValue(1.0f, 0);
    implementation.setHostValue(2.0f, 0);
    EXPECT_FALSE(refValidation.allClose(reference, implementation));

    reference.setHostValue(2.0f, 0);
    implementation.setHostValue(1.0f, 0);
    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

/* ================================================= */

/* ======== CpuIntReferenceValidation tests ======== */

TEST(TestCpuIntReferenceValidationInt32, BasicTensorUsage)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<int32_t> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-25, 25);
    Tensor<int32_t> tensor2(dims);
    makeTensorsEqual<Tensor<int32_t>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationInt8, BasicTensorUsage)
{
    const CpuIntReferenceValidation<int8_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<int8_t> tensor1(dims);
    tensor1.fillTensorWithRandomValues(-128, 127);
    Tensor<int8_t> tensor2(dims);
    makeTensorsEqual<Tensor<int8_t>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationUint8, BasicTensorUsage)
{
    const CpuIntReferenceValidation<uint8_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<uint8_t> tensor1(dims);
    tensor1.fillTensorWithRandomValues(0, 256);
    Tensor<uint8_t> tensor2(dims);
    makeTensorsEqual<Tensor<uint8_t>>(tensor1, tensor2);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}
TEST(TestCpuIntReferenceValidationBool, ComparesLegalTrueValues)
{
    const CpuIntReferenceValidation<bool> refValidation;
    Tensor<bool> reference({2});
    Tensor<bool> implementation({2});
    reference.setHostValue(true, 0);
    reference.setHostValue(false, 1);
    implementation.setHostValue(true, 0);
    implementation.setHostValue(false, 1);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));

    implementation.setHostValue(true, 1);
    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

// TensorNotComparable tests
TEST(TestCpuIntReferenceValidationInt32, TensorNotComparable)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<int32_t> tensor1(dims);
    Tensor<int32_t> tensor2(dims);
    tensor1.fillTensorWithValue(-10);
    tensor2.fillTensorWithValue(10);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationInt8, TensorNotComparable)
{
    const CpuIntReferenceValidation<int8_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<int8_t> tensor1(dims);
    Tensor<int8_t> tensor2(dims);
    tensor1.fillTensorWithValue(-10);
    tensor2.fillTensorWithValue(10);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationUint8, TensorNotComparable)
{
    const CpuIntReferenceValidation<uint8_t> refValidation;
    const std::vector<int64_t> dims = {10, 10};

    Tensor<uint8_t> tensor1(dims);
    Tensor<uint8_t> tensor2(dims);
    tensor1.fillTensorWithValue(-10);
    tensor2.fillTensorWithValue(10);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

namespace
{
template <typename T>
bool intPairAllClose(T reference, T implementation)
{
    const CpuIntReferenceValidation<T> refValidation;
    Tensor<T> referenceTensor({1});
    Tensor<T> implementationTensor({1});
    referenceTensor.setHostValue(reference, 0);
    implementationTensor.setHostValue(implementation, 0);
    return refValidation.allClose(referenceTensor, implementationTensor);
}
} // namespace

TEST(TestCpuIntReferenceValidationInt32, ExtremeInt32PairsAreNotEqual)
{
    constexpr int32_t MIN = std::numeric_limits<int32_t>::min();

    EXPECT_FALSE(intPairAllClose<int32_t>(0, MIN));
    EXPECT_FALSE(intPairAllClose<int32_t>(MIN, 0));
    EXPECT_FALSE(intPairAllClose<int32_t>(1, MIN));
    EXPECT_TRUE(intPairAllClose<int32_t>(MIN, MIN));
    EXPECT_TRUE(intPairAllClose<int32_t>(0, 0));
}

TEST(TestCpuIntReferenceValidationInt8, Int8PairsDifferingBy128OrMoreAreNotEqual)
{
    EXPECT_FALSE(intPairAllClose<int8_t>(126, -128));
    EXPECT_FALSE(intPairAllClose<int8_t>(-128, 126));
    EXPECT_FALSE(intPairAllClose<int8_t>(0, -128));
    EXPECT_FALSE(intPairAllClose<int8_t>(-2, 126));
    EXPECT_TRUE(intPairAllClose<int8_t>(-128, -128));
    EXPECT_TRUE(intPairAllClose<int8_t>(0, 0));
}

TEST(TestCpuIntReferenceValidationUint8, Uint8DifferentValuesAreNotEqual)
{
    EXPECT_FALSE(intPairAllClose<uint8_t>(0, 1));
    EXPECT_FALSE(intPairAllClose<uint8_t>(1, 0));
    EXPECT_FALSE(intPairAllClose<uint8_t>(0, 254));
    EXPECT_TRUE(intPairAllClose<uint8_t>(254, 254));
    EXPECT_TRUE(intPairAllClose<uint8_t>(0, 0));
}

// Edge case: different element counts
TEST(TestCpuIntReferenceValidation, TensorDifferentElementCounts)
{
    const CpuIntReferenceValidation<int32_t> refValidation;

    Tensor<int32_t> tensor1({10, 10});
    Tensor<int32_t> tensor2({5, 5});
    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationStrided, StridedTensorEqual)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<int32_t> tensor1(dims, strides);
    Tensor<int32_t> tensor2(dims, strides);

    // Fill with same values
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value = safeTestTypeCast<int32_t>((indices[0] * 1000) + (indices[1] * 100)
                                                     + (indices[2] * 10) + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, StridedTensorNotEqual)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<int32_t> tensor1(dims, strides);
    Tensor<int32_t> tensor2(dims, strides);

    // Fill tensor1
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value = safeTestTypeCast<int32_t>((indices[0] * 1000) + (indices[1] * 100)
                                                     + (indices[2] * 10) + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    // Change one element in tensor2
    const std::vector<int64_t> indices = {1, 1, 1, 1};
    tensor2.setHostValue(9999.0f, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, StridedTensorAllZeros)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<int32_t> tensor1(dims, strides);
    Tensor<int32_t> tensor2(dims, strides);

    tensor1.fillTensorWithValue(0);
    tensor2.fillTensorWithValue(0);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, StridedTensorDifferentStrides)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides1 = {2, 4, 8, 16};
    const std::vector<int64_t> strides2 = {8, 4, 2, 1}; // Different stride order

    Tensor<int32_t> tensor1(dims, strides1);
    Tensor<int32_t> tensor2(dims, strides2);

    // Set same logical values despite different memory layouts
    iterateAlongDimensions(dims, [&](const std::vector<int64_t>& indices) {
        const auto value
            = safeTestTypeCast<int32_t>(indices[0] + indices[1] + indices[2] + indices[3]);
        tensor1.setHostValue(value, indices);
        tensor2.setHostValue(value, indices);
    });

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, StridedTensorFirstElementDiffers)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<int32_t> tensor1(dims, strides);
    Tensor<int32_t> tensor2(dims, strides);

    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    // Change first element
    const std::vector<int64_t> indices = {0, 0, 0, 0};
    tensor2.setHostValue(2, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, StridedTensorLastElementDiffers)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    const std::vector<int64_t> dims = {2, 2, 2, 2};
    const std::vector<int64_t> strides = {2, 4, 8, 16};

    Tensor<int32_t> tensor1(dims, strides);
    Tensor<int32_t> tensor2(dims, strides);

    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    // Change last element
    const std::vector<int64_t> indices = {1, 1, 1, 1};
    tensor2.setHostValue(2, indices);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidation, TensorSameElementCountDifferentDims)
{
    const CpuIntReferenceValidation<int32_t> refValidation;

    Tensor<int32_t> tensor1({2, 50}); // 100 elements
    Tensor<int32_t> tensor2({10, 10}); // 100 elements
    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    // Should return false because dimensions don't match
    // even though element counts are the same
    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

/* ================================================= */

/* ======== NaN/Inf detection tests (TYPED_TEST across fp types) ======== */

template <typename T>
class CpuFpReferenceValidationNanInf : public ::testing::Test
{
};

using FpValidationTypes = ::testing::Types<float, double, half, bfloat16>;
TYPED_TEST_SUITE(CpuFpReferenceValidationNanInf, FpValidationTypes, );

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenReferenceHasNaN)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenImplementationHasNaN)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor2.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenBothHaveNaN)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillWithSentinelValue();
    tensor2.fillWithSentinelValue();

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenReferenceHasInf)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenImplementationHasNegativeInf)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, FailsWhenBothHaveInf)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationNanInf, PassesForFiniteValues)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

/* ================================================= */

/* ======== Matching infinity opt-in tests (TYPED_TEST across fp types) ======== */

template <typename T>
class CpuFpReferenceValidationMatchingInf : public ::testing::Test
{
};

TYPED_TEST_SUITE(CpuFpReferenceValidationMatchingInf, FpValidationTypes, );

TYPED_TEST(CpuFpReferenceValidationMatchingInf, NegativeInfinitiesEqualOnlyWhenOptedIn)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> strictValidation(epsilon, epsilon);
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation.allClose(tensor1, tensor2));
    EXPECT_TRUE(matchingInfValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationMatchingInf, PositiveInfinitiesEqualOnlyWhenOptedIn)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> strictValidation(epsilon, epsilon);
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation.allClose(tensor1, tensor2));
    EXPECT_TRUE(matchingInfValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationMatchingInf, OppositeSignedInfinitiesAlwaysFail)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> strictValidation(epsilon, epsilon);
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation.allClose(tensor1, tensor2));
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationMatchingInf, FiniteVersusInfinityAlwaysFails)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> strictValidation(epsilon, epsilon);
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation.allClose(tensor1, tensor2));
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));

    tensor1.setHostValue(safeTestTypeCast<TypeParam>(1.0f), 0, 0);
    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation.allClose(tensor1, tensor2));
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationMatchingInf, NaNAlwaysFails)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));

    tensor2.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 0, 0);
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));

    tensor1.setHostValue(safeTestTypeCast<TypeParam>(1.0f), 0, 0);
    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuFpReferenceValidationMatchingInf, FiniteMismatchStillFailsWhenOptedIn)
{
    const float epsilon = validationEpsilon<TypeParam>();
    const CpuFpReferenceValidation<TypeParam> matchingInfValidation(
        epsilon, epsilon, MatchingInfinities::ACCEPTED);
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(-std::numeric_limits<TypeParam>::infinity(), 0, 0);
    tensor2.setHostValue(safeTestTypeCast<TypeParam>(2.0f), 1, 1);

    EXPECT_FALSE(matchingInfValidation.allClose(tensor1, tensor2));
}

TEST(TestCpuFpReferenceValidationMatchingInf, FactorySelectsTheRelaxedComparison)
{
    const auto strictValidation
        = createAllCloseValidator(hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
    const auto matchingInfValidation = createAllCloseMatchingInfinitiesValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        std::numeric_limits<float>::epsilon(),
        std::numeric_limits<float>::epsilon());
    const std::vector<int64_t> dims = {2, 2};

    Tensor<float> tensor1(dims);
    Tensor<float> tensor2(dims);
    tensor1.fillTensorWithValue(1.0f);
    tensor2.fillTensorWithValue(1.0f);

    tensor1.setHostValue(-std::numeric_limits<float>::infinity(), 0, 0);
    tensor2.setHostValue(-std::numeric_limits<float>::infinity(), 0, 0);

    EXPECT_FALSE(strictValidation->allClose(tensor1, tensor2));
    EXPECT_TRUE(matchingInfValidation->allClose(tensor1, tensor2));
}

TEST(TestCpuIntReferenceValidationBoolean, FactoryComparesBooleanOutputsExactly)
{
    const auto validation = createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::BOOLEAN, 1.0f, 1.0f);
    Tensor<bool> expected({4}, {2});
    Tensor<bool> actual({4}, {2});
    expected.fillTensorWithValue(0.0f);
    actual.fillTensorWithValue(0.0f);
    expected.setHostValue(true, 1);
    actual.setHostValue(true, 1);
    EXPECT_TRUE(validation->allClose(expected, actual));
    actual.setHostValue(false, 1);
    EXPECT_FALSE(validation->allClose(expected, actual));
    actual.setHostValue(true, 1);
    actual.setHostValue(true, 3);
    EXPECT_FALSE(validation->allClose(expected, actual));
    EXPECT_THROW(createAllCloseMatchingInfinitiesValidator(
                     hipdnn_flatbuffers_sdk::data_objects::DataType::BOOLEAN, 0.0f, 0.0f),
                 std::runtime_error);
}

TEST(TestCpuFpReferenceValidationMatchingInf, FactoryRejectsIntegerDataTypes)
{
    EXPECT_THROW(createAllCloseMatchingInfinitiesValidator(
                     hipdnn_flatbuffers_sdk::data_objects::DataType::INT32, 0.0f, 0.0f),
                 std::runtime_error);
}

/* ================================================= */

/* ======== Integer sentinel detection tests (TYPED_TEST across int types) ======== */

template <typename T>
class CpuIntReferenceValidationSentinel : public ::testing::Test
{
};

using IntValidationTypes = ::testing::Types<int32_t, int8_t, uint8_t>;
TYPED_TEST_SUITE(CpuIntReferenceValidationSentinel, IntValidationTypes, );

TYPED_TEST(CpuIntReferenceValidationSentinel, FailsWhenReferenceHasSentinel)
{
    const CpuIntReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    tensor1.setHostValue(std::numeric_limits<TypeParam>::max(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuIntReferenceValidationSentinel, FailsWhenImplementationHasSentinel)
{
    const CpuIntReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    tensor2.setHostValue(std::numeric_limits<TypeParam>::max(), 0, 0);

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuIntReferenceValidationSentinel, FailsWhenBothHaveSentinel)
{
    const CpuIntReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillWithSentinelValue();
    tensor2.fillWithSentinelValue();

    EXPECT_FALSE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuIntReferenceValidationSentinel, PassesForNonSentinelValues)
{
    const CpuIntReferenceValidation<TypeParam> refValidation;
    const std::vector<int64_t> dims = {2, 2};

    Tensor<TypeParam> tensor1(dims);
    Tensor<TypeParam> tensor2(dims);
    tensor1.fillTensorWithValue(1);
    tensor2.fillTensorWithValue(1);

    EXPECT_TRUE(refValidation.allClose(tensor1, tensor2));
}

TYPED_TEST(CpuIntReferenceValidationSentinel, AnEqualSentinelStillFailsAfterTheExactComparison)
{
    EXPECT_FALSE(intPairAllClose<TypeParam>(std::numeric_limits<TypeParam>::max(),
                                            std::numeric_limits<TypeParam>::max()));
}

/* ================================================= */

/* ======== Ragged comparison tests (TYPED_TEST across fp types) ======== */

template <typename T>
class CpuFpReferenceValidationRagged : public ::testing::Test
{
};

using RaggedFpValidationTypes = ::testing::Types<float, half, bfloat16>;
TYPED_TEST_SUITE(CpuFpReferenceValidationRagged, RaggedFpValidationTypes, );

TYPED_TEST(CpuFpReferenceValidationRagged, PassesForIdenticalTensors)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceValidationRagged, SkipsInBlockNaNReference)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);
    reference.setHostValue(std::numeric_limits<TypeParam>::quiet_NaN(), 1, 1, 2, 1);
    implementation.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceValidationRagged, FailsForInBlockDifference)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);
    implementation.setHostValue(TypeParam(2.0f), 1, 1, 2, 1);

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceValidationRagged, FailsWhenEveryReferenceValueIsNaN)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(std::numeric_limits<float>::quiet_NaN());
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f);

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceValidationRagged, FailsForMismatchedRaggedLayouts)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto reference = createRaggedSdpaTensor<TypeParam>(0.5f);
    auto implementation = createRaggedSdpaTensor<TypeParam>(0.5f, {0, 3, 5});

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TYPED_TEST(CpuFpReferenceValidationRagged, FailsForRaggedAgainstDense)
{
    const CpuFpReferenceValidation<TypeParam> refValidation;
    auto ragged = createRaggedSdpaTensor<TypeParam>(0.5f);
    Tensor<TypeParam> dense(RAGGED_SDPA_DIMS);
    dense.fillTensorWithValue(0.5f);

    EXPECT_FALSE(refValidation.allClose(ragged, dense));
    EXPECT_FALSE(refValidation.allClose(dense, ragged));
}

TEST(TestCpuIntReferenceValidationRagged, PassesForIdenticalTensors)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    auto reference = createRaggedSdpaTensor<int32_t>(7.0f);
    auto implementation = createRaggedSdpaTensor<int32_t>(7.0f);

    EXPECT_TRUE(refValidation.allClose(reference, implementation));
}

TEST(TestCpuIntReferenceValidationRagged, FailsForInBlockDifference)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    auto reference = createRaggedSdpaTensor<int32_t>(7.0f);
    auto implementation = createRaggedSdpaTensor<int32_t>(7.0f);
    implementation.setHostValue(8, 1, 1, 2, 1);

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

TEST(TestCpuIntReferenceValidationRagged, FailsForMismatchedRaggedLayouts)
{
    const CpuIntReferenceValidation<int32_t> refValidation;
    auto reference = createRaggedSdpaTensor<int32_t>(7.0f);
    auto implementation = createRaggedSdpaTensor<int32_t>(7.0f, {0, 3, 5});

    EXPECT_FALSE(refValidation.allClose(reference, implementation));
}

/* ================================================= */

// fp8 outputs (cuDNN sdpa_fp8 O) get a validator from the data-type factory, which compares
// decoded values: one fp8 step apart fails a tight tolerance and passes a loose one.
TEST(TestCpuFpReferenceValidationFp8, FactoryComparesDecodedValues)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto check = [](DataType dataType, auto tag) {
        using Fp8 = decltype(tag);
        Tensor<Fp8> a({4});
        Tensor<Fp8> b({4});
        for(int64_t i = 0; i < 4; ++i)
        {
            a.setHostValue(Fp8(1.0f + static_cast<float>(i)), i);
            b.setHostValue(Fp8(1.0f + static_cast<float>(i)), i);
        }
        EXPECT_TRUE(createAllCloseValidator(dataType, 1e-3f, 1e-3f)->allClose(a, b));
        b.setHostValue(Fp8(4.5f), 3); // the next E4M3 value after 4
        EXPECT_FALSE(createAllCloseValidator(dataType, 1e-3f, 1e-3f)->allClose(a, b));
        EXPECT_TRUE(createAllCloseValidator(dataType, 0.0f, 0.13f)->allClose(a, b));
    };
    check(DataType::FP8_E4M3, fp8_e4m3{});
    check(DataType::FP8_E4M3_FNUZ, fp8_e4m3_fnuz{});
}

TEST(TestCpuFpReferenceValidationScaleFactor, FactoryComparesDecodedValues)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    Tensor<fp8_e8m0> ref({4});
    Tensor<fp8_e8m0> impl({4});
    for(int64_t i = 0; i < 4; ++i)
    {
        ref.setHostValue(fp8_e8m0(1.0f), i);
        impl.setHostValue(fp8_e8m0(1.0f), i);
    }

    const auto validator = createAllCloseValidator(DataType::FP8_E8M0, 0.0f, 0.0f);
    EXPECT_TRUE(validator->allClose(ref, impl));

    impl.setHostValue(fp8_e8m0(2.0f), 2);
    EXPECT_FALSE(validator->allClose(ref, impl));

    impl.setHostValue(std::numeric_limits<fp8_e8m0>::quiet_NaN(), 2);
    EXPECT_FALSE(validator->allClose(ref, impl));
}

TEST(TestCpuFpReferenceValidationFourBit, UnpackedPackedAndMixedCompareLogically)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const std::vector<int64_t> dims = {2, 3, 2};
    const std::vector<int64_t> strides = {6, 2, 1};
    const std::vector<int64_t> nhwcStrides = {6, 1, 3};

    PackedFp4Tensor packedRef(dims, strides);
    PackedFp4Tensor packedSame(dims, strides);
    Tensor<fp4_e2m1> unpackedSame(dims, strides);
    packedRef.fillTensorWithRandomValues(-4.0f, 4.0f, 42);
    packedSame.fillTensorWithRandomValues(-4.0f, 4.0f, 42);
    unpackedSame.fillTensorWithRandomValues(-4.0f, 4.0f, 42);

    const auto validator = createAllCloseValidator(DataType::FP4_E2M1, 0.0f, 0.0f);
    EXPECT_TRUE(validator->allClose(packedRef, packedSame));
    EXPECT_TRUE(validator->allClose(packedRef, unpackedSame));
    EXPECT_TRUE(validator->allClose(unpackedSame, packedRef));

    // Non-row-major dense layout must compare identically
    PackedFp4Tensor nhwcPacked(dims, nhwcStrides);
    Tensor<fp4_e2m1> nhwcUnpacked(dims, nhwcStrides);
    nhwcPacked.fillTensorWithRandomValues(-4.0f, 4.0f, 77);
    nhwcUnpacked.fillTensorWithRandomValues(-4.0f, 4.0f, 77);
    EXPECT_TRUE(validator->allClose(nhwcPacked, nhwcUnpacked));

    unpackedSame.setHostValue(fp4_e2m1(6.0f), 1, 2, 1);
    if(static_cast<float>(unpackedSame.getHostValue(1, 2, 1)) == 6.0f)
    {
        Tensor<fp4_e2m1> fixedUnpacked(dims);
        PackedFp4Tensor fixedPacked(dims, strides);
        fixedUnpacked.fillTensorWithValue(1.0f);
        fixedPacked.fillTensorWithValue(1.0f);
        fixedUnpacked.setHostValue(fp4_e2m1(3.0f), 1, 1, 1);
        EXPECT_FALSE(validator->allClose(fixedPacked, fixedUnpacked));
        EXPECT_FALSE(validator->allClose(fixedUnpacked, fixedPacked));
    }
}

TEST(TestCpuFpReferenceValidationSixBit, UnpackedPackedAndMixedCompareLogically)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto checkType = [](DataType dataType, auto tag) {
        using Fp6 = decltype(tag);
        const std::vector<int64_t> dims = {2, 5};
        const std::vector<int64_t> strides = {5, 1};

        PackedFp6Tensor<Fp6> packedRef(dims, strides);
        PackedFp6Tensor<Fp6> packedSame(dims, strides);
        Tensor<Fp6> unpackedSame(dims, strides);
        packedRef.fillTensorWithRandomValues(-3.0f, 3.0f, 123);
        packedSame.fillTensorWithRandomValues(-3.0f, 3.0f, 123);
        unpackedSame.fillTensorWithRandomValues(-3.0f, 3.0f, 123);

        const auto validator = createAllCloseValidator(dataType, 0.0f, 0.0f);
        EXPECT_TRUE(validator->allClose(packedRef, packedSame));
        EXPECT_TRUE(validator->allClose(packedRef, unpackedSame));
        EXPECT_TRUE(validator->allClose(unpackedSame, packedRef));

        PackedFp6Tensor<Fp6> fixedPacked(dims, strides);
        Tensor<Fp6> fixedUnpacked(dims, strides);
        fixedPacked.fillTensorWithValue(1.0f);
        fixedUnpacked.fillTensorWithValue(1.0f);
        fixedUnpacked.setHostValue(Fp6(2.5f), 1, 4);
        EXPECT_FALSE(validator->allClose(fixedPacked, fixedUnpacked));
        EXPECT_FALSE(validator->allClose(fixedUnpacked, fixedPacked));
    };

    checkType(DataType::FP6_E2M3, fp6_e2m3{});
    checkType(DataType::FP6_E3M2, fp6_e3m2{});
}

TEST(TestCpuIntReferenceValidationWide, FactoryComparesValuesAndRejectsSentinelsAndMatchingInf)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto validator = createAllCloseValidator(DataType::INT64, 1.0f, 1.0f);

    Tensor<int64_t> ref({4});
    Tensor<int64_t> impl({4});
    ref.setHostValue(std::numeric_limits<int64_t>::min(), 0);
    impl.setHostValue(std::numeric_limits<int64_t>::min(), 0);
    ref.setHostValue(0, 1);
    impl.setHostValue(0, 1);
    ref.setHostValue(1234567890123LL, 2);
    impl.setHostValue(1234567890123LL, 2);
    ref.setHostValue(-42, 3);
    impl.setHostValue(-42, 3);

    EXPECT_TRUE(validator->allClose(ref, impl));

    impl.setHostValue(1234567890124LL, 2);
    EXPECT_FALSE(validator->allClose(ref, impl));

    // Sentinel (INT64_MAX) fails even when both sides match
    ref.setHostValue(std::numeric_limits<int64_t>::max(), 2);
    impl.setHostValue(std::numeric_limits<int64_t>::max(), 2);
    EXPECT_FALSE(validator->allClose(ref, impl));

    EXPECT_THROW(createAllCloseMatchingInfinitiesValidator(DataType::INT64, 0.0f, 0.0f),
                 std::runtime_error);
}
