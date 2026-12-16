// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

namespace
{

// ============================================================================
// Floating-point validation tests
// ============================================================================

template <typename T>
class TestGpuFpValidation : public ::testing::Test
{
};

using FpTypes = ::testing::Types<float, HalfType, BFloat16Type, double>;
TYPED_TEST_SUITE(TestGpuFpValidation, FpTypes, );

TYPED_TEST(TestGpuFpValidation, ExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3, 4});
    Tensor<TypeParam> impl({2, 3, 4});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    // Copy ref data into impl so they are identical
    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = refHost[i];
    }

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, WithinTolerancePasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4, 4});
    Tensor<TypeParam> impl({4, 4});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        // Add small perturbation within tolerance
        implHost[i] = static_cast<TypeParam>(static_cast<float>(refHost[i]) + 1e-6f);
    }

    const float tolerance = 1e-4f;
    const GpuFpReferenceValidation<TypeParam> validator(tolerance, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, BeyondToleranceFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4, 4});
    Tensor<TypeParam> impl({4, 4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(2.0f);
    }

    const float tolerance = 1e-6f;
    const GpuFpReferenceValidation<TypeParam> validator(tolerance, 0.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, NaNFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to NaN in the implementation
    implHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, NaNInReferenceFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to NaN in the reference
    refHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, InfFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to Inf in the reference
    refHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::infinity());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, InfInImplementationFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(1.0f);
    }

    // Set one element to Inf in the implementation
    implHost[0] = static_cast<TypeParam>(std::numeric_limits<float>::infinity());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, SingleElementExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({1});
    Tensor<TypeParam> impl({1});

    ref.memory().hostData()[0] = static_cast<TypeParam>(1.0f);
    impl.memory().hostData()[0] = static_cast<TypeParam>(1.0f);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, DimensionMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3});
    Tensor<TypeParam> impl({3, 2});

    const GpuFpReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, EmptyTensorsPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref(std::vector<int64_t>{});
    Tensor<TypeParam> impl(std::vector<int64_t>{});

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpValidation, RelativeToleranceWorks)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();

    // Large values with small relative difference
    refHost[0] = static_cast<TypeParam>(100.0f);
    implHost[0] = static_cast<TypeParam>(100.05f);

    refHost[1] = static_cast<TypeParam>(100.0f);
    implHost[1] = static_cast<TypeParam>(100.05f);

    refHost[2] = static_cast<TypeParam>(100.0f);
    implHost[2] = static_cast<TypeParam>(100.05f);

    refHost[3] = static_cast<TypeParam>(100.0f);
    implHost[3] = static_cast<TypeParam>(100.05f);

    // rtol=0.001 gives threshold = 0.0 + 0.001 * 100.0 = 0.1 > 0.05 => pass
    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.001f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// ============================================================================
// Integer validation tests
// ============================================================================

template <typename T>
class TestGpuIntValidation : public ::testing::Test
{
};

using IntTypes = ::testing::Types<int8_t, uint8_t, int32_t>;
TYPED_TEST_SUITE(TestGpuIntValidation, IntTypes, );

TYPED_TEST(TestGpuIntValidation, ExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3, 4});
    Tensor<TypeParam> impl({2, 3, 4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(i % 10);
        implHost[i] = static_cast<TypeParam>(i % 10);
    }

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, MismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1);
        implHost[i] = static_cast<TypeParam>(1);
    }

    // Introduce a single mismatch
    implHost[2] = static_cast<TypeParam>(2);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, SingleElementExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({1});
    Tensor<TypeParam> impl({1});

    ref.memory().hostData()[0] = static_cast<TypeParam>(5);
    impl.memory().hostData()[0] = static_cast<TypeParam>(5);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, DimensionMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({2, 3});
    Tensor<TypeParam> impl({3, 2});

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntValidation, EmptyTensorsPasses)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref(std::vector<int64_t>{});
    Tensor<TypeParam> impl(std::vector<int64_t>{});

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// Tensor::fillWithSentinelValue() leaves the type's maximum in an unwritten integer
// output. If neither the engine nor the reference wrote an element, both sides hold it
// and are equal, and the comparison must still fail, as CpuIntReferenceValidation does.
TYPED_TEST(TestGpuIntValidation, SentinelValueFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4});
    Tensor<TypeParam> impl({4});
    ref.fillWithValue(static_cast<TypeParam>(1));
    impl.fillWithValue(static_cast<TypeParam>(1));
    ref.memory().hostData()[2] = std::numeric_limits<TypeParam>::max();
    impl.memory().hostData()[2] = std::numeric_limits<TypeParam>::max();

    const GpuIntReferenceValidation<TypeParam> gpu;
    const CpuIntReferenceValidation<TypeParam> cpu;
    EXPECT_FALSE(gpu.allClose(ref, impl));
    EXPECT_FALSE(cpu.allClose(ref, impl));
}

// ============================================================================
// Factory function tests
// ============================================================================

TEST(TestGpuValidatorFactory, CreatesFloatValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::FLOAT);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesHalfValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::HALF);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesBfloat16Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::BFLOAT16);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesDoubleValidator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::DOUBLE);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesInt8Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT8);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesUint8Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::UINT8);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, CreatesInt32Validator)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT32);
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, FloatValidatorPassesMatchingData)
{
    SKIP_IF_NO_DEVICES();

    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::FLOAT, 0.0f, 0.0f);
    ASSERT_NE(validator, nullptr);

    Tensor<float> ref({4});
    Tensor<float> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<float>(i);
        implHost[i] = static_cast<float>(i);
    }

    ASSERT_TRUE(validator->allClose(ref, impl));

    // Introduce a mismatch to confirm the validator actually checks values
    implHost[0] = 999.0f;
    impl.markHostModified();
    ASSERT_FALSE(validator->allClose(ref, impl));
}

TEST(TestGpuValidatorFactory, Int32ValidatorPassesMatchingData)
{
    SKIP_IF_NO_DEVICES();

    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT32);
    ASSERT_NE(validator, nullptr);

    Tensor<int32_t> ref({4});
    Tensor<int32_t> impl({4});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<int32_t>(i);
        implHost[i] = static_cast<int32_t>(i);
    }

    ASSERT_TRUE(validator->allClose(ref, impl));

    // Introduce a mismatch to confirm the validator actually checks values
    implHost[0] = 999;
    impl.markHostModified();
    ASSERT_FALSE(validator->allClose(ref, impl));
}

TEST(TestGpuValidatorFactory, ThrowsOnUnsupportedType)
{
    ASSERT_THROW(createGpuAllCloseValidator(hipdnn_frontend::DataType::INT4), std::runtime_error);
    ASSERT_THROW(createGpuAllCloseValidator(hipdnn_frontend::DataType::NOT_SET),
                 std::runtime_error);
}

TEST(TestGpuValidatorFactory, TemplatedCreatesFloat)
{
    const auto validator = createGpuAllCloseValidator<float>();
    ASSERT_NE(validator, nullptr);
}

TEST(TestGpuValidatorFactory, TemplatedCreatesInt32)
{
    const auto validator = createGpuAllCloseValidator<int32_t>();
    ASSERT_NE(validator, nullptr);
}

// ============================================================================
// Ragged rejection tests
// ============================================================================

const std::vector<int64_t> K_RAGGED_DIMS = {2, 2, 3, 2};
const std::vector<int64_t> K_RAGGED_STRIDES = {12, 2, 4, 1};

template <typename T>
RaggedTensor<T> makeRaggedTensor()
{
    const std::vector<int32_t> offsets = {0, 8, 20};
    const auto offsetTensor = std::make_shared<Tensor<int32_t>>(
        std::vector<int64_t>{static_cast<int64_t>(offsets.size()), 1, 1, 1});
    for(size_t i = 0; i < offsets.size(); ++i)
    {
        offsetTensor->setHostValue(offsets[i], static_cast<int64_t>(i), 0, 0, 0);
    }
    return RaggedTensor<T>(K_RAGGED_DIMS, K_RAGGED_STRIDES, SDPA_SEQ_AXIS, offsetTensor);
}

template <typename T>
void expectRaggedRejected(const IReferenceValidation& validator)
{
    auto reference = makeRaggedTensor<T>();
    auto implementation = makeRaggedTensor<T>();
    EXPECT_THROW(validator.allClose(reference, implementation), std::invalid_argument);

    Tensor<T> dense(K_RAGGED_DIMS, K_RAGGED_STRIDES);
    EXPECT_THROW(validator.allClose(dense, implementation), std::invalid_argument);
}

TEST(TestGpuValidationRaggedRejection, FpValidatorThrowsOnRaggedTensors)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::FLOAT);
    ASSERT_NE(validator, nullptr);
    expectRaggedRejected<float>(*validator);
}

TEST(TestGpuValidationRaggedRejection, IntValidatorThrowsOnRaggedTensors)
{
    const auto validator = createGpuAllCloseValidator(hipdnn_frontend::DataType::INT32);
    ASSERT_NE(validator, nullptr);
    expectRaggedRejected<int32_t>(*validator);
}

TEST(TestGpuValidationRaggedRejection, RmsValidatorThrowsOnRaggedTensors)
{
    const auto validator = createGpuRmsValidator(hipdnn_frontend::DataType::FLOAT, 1e-5f);
    ASSERT_NE(validator, nullptr);
    expectRaggedRejected<float>(*validator);
}

// ============================================================================
// Constructor validation tests
// ============================================================================

TEST(TestGpuFpValidationConstruction, NegativeAbsoluteToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(-1.0f, 0.0f), std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, NegativeRelativeToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(0.0f, -1.0f), std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, NaNToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(std::numeric_limits<float>::quiet_NaN(), 0.0f),
                 std::invalid_argument);
}

TEST(TestGpuFpValidationConstruction, InfToleranceThrows)
{
    ASSERT_THROW(GpuFpReferenceValidation<float>(std::numeric_limits<float>::infinity(), 0.0f),
                 std::invalid_argument);
}

// ============================================================================
// GPU vs CPU consistency tests
// ============================================================================

template <typename T>
class TestGpuVsCpuValidation : public ::testing::Test
{
};

using GpuCpuFpTypes = ::testing::Types<float, HalfType, BFloat16Type, double>;
TYPED_TEST_SUITE(TestGpuVsCpuValidation, GpuCpuFpTypes, );

TYPED_TEST(TestGpuVsCpuValidation, AgreeOnPass)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({8, 8});
    Tensor<TypeParam> impl({8, 8});

    fillWithRandomValues(ref, static_cast<TypeParam>(-1.0f), static_cast<TypeParam>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = static_cast<TypeParam>(static_cast<float>(refHost[i]) + 1e-7f);
    }

    const float atol = 1e-4f;
    const float rtol = 0.0f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree: GPU=" << gpuResult << ", CPU=" << cpuResult;
}

TYPED_TEST(TestGpuVsCpuValidation, AgreeOnFail)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({8, 8});
    Tensor<TypeParam> impl({8, 8});

    auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        refHost[i] = static_cast<TypeParam>(1.0f);
        implHost[i] = static_cast<TypeParam>(2.0f);
    }

    const float atol = 1e-6f;
    const float rtol = 1e-6f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree: GPU=" << gpuResult << ", CPU=" << cpuResult;
}

TEST(TestGpuVsCpuValidationFp64, AgreeBeyondFloatRangeAndResolution)
{
    SKIP_IF_NO_DEVICES();

    struct Case
    {
        double reference;
        double implementation;
        float atol;
        float rtol;
        bool expectedPass;
    };
    const double aboveFloatMax = 1e39;
    const std::vector<Case> cases = {
        {1e300, 1e300 * (1.0 + 5e-7), 0.0f, 1e-6f, true},
        {1e300, 1e301, 0.0f, 1e-6f, false},
        {1e300, -1e300, 0.0f, 1e-6f, false},
        {aboveFloatMax, aboveFloatMax * (1.0 + 5e-7), 0.0f, 1e-6f, true},
        {aboveFloatMax, 2.0 * aboveFloatMax, 0.0f, 1e-6f, false},
        {aboveFloatMax, 1.0, 0.0f, 1e-6f, false},
        {1.0, 1.0 + 1e-13, 1e-12f, 0.0f, true},
        {1.0, 1.0 + 1e-9, 1e-12f, 0.0f, false},
    };

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(::testing::Message()
                     << "reference=" << testCase.reference
                     << " implementation=" << testCase.implementation << " atol=" << testCase.atol
                     << " rtol=" << testCase.rtol);

        Tensor<double> ref({1});
        Tensor<double> impl({1});
        ref.memory().hostData()[0] = testCase.reference;
        impl.memory().hostData()[0] = testCase.implementation;

        const GpuFpReferenceValidation<double> gpuValidator(testCase.atol, testCase.rtol);
        const CpuFpReferenceValidation<double> cpuValidator(testCase.atol, testCase.rtol);

        EXPECT_EQ(gpuValidator.allClose(ref, impl), testCase.expectedPass);
        EXPECT_EQ(cpuValidator.allClose(ref, impl), testCase.expectedPass);
    }
}

// ============================================================================
// Large tensor test
// ============================================================================

TEST(TestGpuFpValidationLargeTensor, LargeTensorExactMatch)
{
    SKIP_IF_NO_DEVICES();

    // Test with a reasonably large tensor (64K elements)
    Tensor<float> ref({64, 32, 32});
    Tensor<float> impl({64, 32, 32});

    fillWithRandomValues(ref, -1.0f, 1.0f, 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    ref.memory().hostData();

    const auto* refHost = ref.memory().hostData();
    auto* implHost = impl.memory().hostData();
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        implHost[i] = refHost[i];
    }

    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// ============================================================================
// Strided (unpacked) tensor validation tests
// ============================================================================

// Increment a multi-dimensional index counter (innermost-first).
// Returns false when all positions have been exhausted (wraps back to zero).
inline bool incrementIndices(std::vector<int64_t>& indices, const std::vector<int64_t>& dims)
{
    for(auto d = indices.size(); d-- > 0;)
    {
        if(++indices[d] < dims[d])
        {
            return true;
        }
        indices[d] = 0;
    }
    return false;
}

// Helper: copy data element-wise between two tensors with potentially different strides.
// Both tensors must have the same dims.
template <typename T>
void copyByLogicalIndex(Tensor<T>& dst, const Tensor<T>& src)
{
    const auto& dims = src.dims();
    std::vector<int64_t> indices(dims.size(), 0);
    for(size_t i = 0; i < src.elementCount(); ++i)
    {
        dst(indices) = src(indices);
        incrementIndices(indices, dims);
    }
}

template <typename T>
class TestGpuFpStridedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuFpStridedValidation, FpTypes, );

TYPED_TEST(TestGpuFpStridedValidation, StridedExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    // Non-contiguous strides: N-stride is 120 instead of 60, creating gaps
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    ASSERT_FALSE(ref.isPacked());

    // Fill ref with values via logical indices
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);
        incrementIndices(indices, dims);
    }

    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, StridedMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill both with same data
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(1.0f);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    // Inject mismatch at a specific logical position
    impl(1, 2, 3, 4) = static_cast<TypeParam>(999.0f);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, RefPackedImplStridedPasses)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> implStrides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims); // packed NCHW
    Tensor<TypeParam> impl(dims, implStrides); // strided (gaps in N dim)

    ASSERT_TRUE(ref.isPacked());
    ASSERT_FALSE(impl.isPacked());

    // Fill ref with values
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);

        incrementIndices(indices, dims);
    }

    // Copy by logical index so impl has the same logical values in NHWC layout
    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// NCHW-packed and NHWC-packed are both packed, but pair different logical elements at
// the same memory offset. Only identical strides may take the linear fast path.
TYPED_TEST(TestGpuFpStridedValidation, DifferentlyPackedLayoutsCompareLogically)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> nhwcStrides = {60, 1, 15, 3};
    Tensor<TypeParam> ref(dims); // packed NCHW
    Tensor<TypeParam> impl(dims, nhwcStrides); // packed NHWC

    ASSERT_TRUE(ref.isPacked());
    ASSERT_TRUE(impl.isPacked());

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(static_cast<float>(i) * 0.1f);

        incrementIndices(indices, dims);
    }
    copyByLogicalIndex(impl, ref);

    const GpuFpReferenceValidation<TypeParam> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuFpStridedValidation, StridedNaNFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill both with 1.0
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(1.0f);
        impl(indices) = static_cast<TypeParam>(1.0f);

        incrementIndices(indices, dims);
    }

    // Inject NaN at a position that would be missed if kernel used linear indexing
    impl(1, 2, 1, 3) = static_cast<TypeParam>(std::numeric_limits<float>::quiet_NaN());

    const GpuFpReferenceValidation<TypeParam> validator(1.0f, 1.0f);
    ASSERT_FALSE(validator.allClose(ref, impl));
}

// Strided integer tests

template <typename T>
class TestGpuIntStridedValidation : public ::testing::Test
{
};

TYPED_TEST_SUITE(TestGpuIntStridedValidation, IntTypes, );

TYPED_TEST(TestGpuIntStridedValidation, StridedExactMatchPasses)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(i % 10);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_TRUE(validator.allClose(ref, impl));
}

TYPED_TEST(TestGpuIntStridedValidation, StridedMismatchFails)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(1);
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    impl(1, 2, 3, 4) = static_cast<TypeParam>(9);

    const GpuIntReferenceValidation<TypeParam> validator;
    ASSERT_FALSE(validator.allClose(ref, impl));
}

// GPU vs CPU consistency for strided tensors

TYPED_TEST(TestGpuVsCpuValidation, StridedAgreeOnPass)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 4, 4, 4};
    const std::vector<int64_t> strides = {128, 16, 4, 1}; // N-stride doubled for gaps
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    // Fill with identical data via logical indices
    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<TypeParam>(static_cast<float>(i) * 0.01f);
        ref(indices) = val;
        impl(indices) = static_cast<TypeParam>(static_cast<float>(val) + 1e-7f);

        incrementIndices(indices, dims);
    }

    const float atol = 1e-4f;
    const float rtol = 0.0f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU validators disagree (strided): GPU=" // NOLINT(readability-implicit-bool-conversion)
        << gpuResult << ", CPU=" << cpuResult;
}

TYPED_TEST(TestGpuVsCpuValidation, StridedAgreeOnFail)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 4, 4, 4};
    const std::vector<int64_t> strides = {128, 16, 4, 1};
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    std::vector<int64_t> indices(4, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        ref(indices) = static_cast<TypeParam>(1.0f);
        impl(indices) = static_cast<TypeParam>(2.0f);

        incrementIndices(indices, dims);
    }

    const float atol = 1e-6f;
    const float rtol = 1e-6f;

    const GpuFpReferenceValidation<TypeParam> gpuValidator(atol, rtol);
    const CpuFpReferenceValidation<TypeParam> cpuValidator(atol, rtol);

    const auto gpuResult = gpuValidator.allClose(ref, impl);
    const auto cpuResult = cpuValidator.allClose(ref, impl);

    ASSERT_EQ(gpuResult, cpuResult)
        << "GPU and CPU disagree (strided fail): GPU=" // NOLINT(readability-implicit-bool-conversion)
        << gpuResult << ", CPU=" << cpuResult;
}

// High-dimensional strided test

TEST(TestGpuFpValidationStrided, HighDimensionStridedPasses)
{
    SKIP_IF_NO_DEVICES();

    // 6D tensor with non-packed strides (stride[5]=2 instead of 1)
    const std::vector<int64_t> dims = {2, 2, 2, 2, 2, 3};
    const std::vector<int64_t> strides = {192, 96, 48, 24, 12, 2};
    Tensor<float> ref(dims, strides);
    Tensor<float> impl(dims, strides);

    ASSERT_FALSE(ref.isPacked());

    std::vector<int64_t> indices(6, 0);
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const auto val = static_cast<float>(i) * 0.1f;
        ref(indices) = val;
        impl(indices) = val;

        incrementIndices(indices, dims);
    }

    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    ASSERT_TRUE(validator.allClose(ref, impl));
}

// ============================================================================
// Extended FP8 / MX / sub-byte parity with CPU (all 17 allClose dtypes)
// ============================================================================

template <typename T>
class TestGpuFpExtendedValidation : public ::testing::Test
{
};

using ExtendedFpTypes = ::testing::
    Types<fp8_e4m3, fp8_e4m3_fnuz, fp8_e5m2, fp8_e5m2_fnuz, fp8_e8m0, fp4_e2m1, fp6_e2m3, fp6_e3m2>;
TYPED_TEST_SUITE(TestGpuFpExtendedValidation, ExtendedFpTypes, );

TYPED_TEST(TestGpuFpExtendedValidation, FactoryMatchesCpuOnPassAndFail)
{
    SKIP_IF_NO_DEVICES();

    const auto sdkType = nativeTypeToDataType<TypeParam>();
    const auto feType = sdkToFrontendDataType(sdkType);

    Tensor<TypeParam> ref({4, 3});
    Tensor<TypeParam> impl({4, 3});
    for(size_t i = 0; i < ref.elementCount(); ++i)
    {
        const float val = (i % 2 == 0) ? 1.0f : 2.0f;
        ref.memory().hostData()[i] = static_cast<TypeParam>(val);
        impl.memory().hostData()[i] = static_cast<TypeParam>(val);
    }

    const auto gpuValidator = createGpuAllCloseValidator(feType, 0.0f, 0.0f);
    const auto cpuValidator = createAllCloseValidator(sdkType, 0.0f, 0.0f);
    EXPECT_TRUE(gpuValidator->allClose(ref, impl));
    EXPECT_TRUE(cpuValidator->allClose(ref, impl));

    // Introduce a difference representable in every FP8/MX format (1.0 -> 4.0)
    impl.memory().hostData()[5] = static_cast<TypeParam>(4.0f);
    impl.markHostModified();
    EXPECT_FALSE(gpuValidator->allClose(ref, impl));
    EXPECT_FALSE(cpuValidator->allClose(ref, impl));
}

TEST(TestGpuPackedSubByteValidation, PackedAndMixedCompareIdenticallyToCpu)
{
    SKIP_IF_NO_DEVICES();

    const auto checkSubByte = [](auto tag, const auto makePacked) {
        using Elem = decltype(tag);
        const auto sdkType = nativeTypeToDataType<Elem>();
        const auto feType = sdkToFrontendDataType(sdkType);
        const auto gpuValidator = createGpuAllCloseValidator(feType, 0.0f, 0.0f);
        const auto cpuValidator = createAllCloseValidator(sdkType, 0.0f, 0.0f);

        const std::vector<int64_t> dims = {2, 3, 2};
        const std::vector<int64_t> rowMajorStrides = {6, 2, 1};
        const std::vector<int64_t> nhwcStrides = {6, 1, 3};

        auto packedRef = makePacked(dims, rowMajorStrides);
        auto packedSame = makePacked(dims, rowMajorStrides);
        Tensor<Elem> unpackedSame(dims, rowMajorStrides);
        packedRef.fillTensorWithRandomValues(-3.0f, 3.0f, 55);
        packedSame.fillTensorWithRandomValues(-3.0f, 3.0f, 55);
        unpackedSame.fillTensorWithRandomValues(-3.0f, 3.0f, 55);

        EXPECT_TRUE(gpuValidator->allClose(packedRef, packedSame));
        EXPECT_TRUE(cpuValidator->allClose(packedRef, packedSame));
        EXPECT_TRUE(gpuValidator->allClose(packedRef, unpackedSame));
        EXPECT_TRUE(cpuValidator->allClose(packedRef, unpackedSame));
        EXPECT_TRUE(gpuValidator->allClose(unpackedSame, packedRef));
        EXPECT_TRUE(cpuValidator->allClose(unpackedSame, packedRef));

        // Non-row-major dense layout (NHWC) vs matching NHWC unpacked and row-major unpacked
        auto nhwcPacked = makePacked(dims, nhwcStrides);
        Tensor<Elem> nhwcUnpacked(dims, nhwcStrides);
        nhwcPacked.fillTensorWithRandomValues(-3.0f, 3.0f, 77);
        nhwcUnpacked.fillTensorWithRandomValues(-3.0f, 3.0f, 77);
        EXPECT_TRUE(gpuValidator->allClose(nhwcPacked, nhwcUnpacked));
        EXPECT_TRUE(cpuValidator->allClose(nhwcPacked, nhwcUnpacked));

        Tensor<Elem> rowMajorUnpacked(dims, rowMajorStrides);
        iterateAlongDimensions(dims, [&](const std::vector<int64_t>& idx) {
            rowMajorUnpacked.setHostValue(nhwcUnpacked.getHostValue(idx), idx);
        });
        EXPECT_TRUE(gpuValidator->allClose(nhwcPacked, rowMajorUnpacked));
        EXPECT_TRUE(cpuValidator->allClose(nhwcPacked, rowMajorUnpacked));

        // Single-element mismatch in packed vs unpacked
        auto fixedPacked = makePacked(dims, rowMajorStrides);
        Tensor<Elem> fixedUnpacked(dims, rowMajorStrides);
        fixedPacked.fillTensorWithValue(1.0f);
        fixedUnpacked.fillTensorWithValue(1.0f);
        fixedUnpacked.setHostValue(static_cast<Elem>(4.0f), 1, 2, 1);

        EXPECT_FALSE(gpuValidator->allClose(fixedPacked, fixedUnpacked));
        EXPECT_FALSE(cpuValidator->allClose(fixedPacked, fixedUnpacked));
        EXPECT_FALSE(gpuValidator->allClose(fixedUnpacked, fixedPacked));
        EXPECT_FALSE(cpuValidator->allClose(fixedUnpacked, fixedPacked));
    };

    checkSubByte(fp4_e2m1{}, [](const auto& d, const auto& s) { return PackedFp4Tensor(d, s); });
    checkSubByte(fp6_e2m3{},
                 [](const auto& d, const auto& s) { return PackedFp6Tensor<fp6_e2m3>(d, s); });
    checkSubByte(fp6_e3m2{},
                 [](const auto& d, const auto& s) { return PackedFp6Tensor<fp6_e3m2>(d, s); });
}

// ============================================================================
// Extended integer/bool validation (int64_t, bool)
// ============================================================================

template <typename T>
class TestGpuIntExtendedValidation : public ::testing::Test
{
};

using ExtendedIntTypes = ::testing::Types<int64_t, bool>;
TYPED_TEST_SUITE(TestGpuIntExtendedValidation, ExtendedIntTypes, );

TYPED_TEST(TestGpuIntExtendedValidation, FactoryMatchesCpuForExactAndStridedAndSentinels)
{
    SKIP_IF_NO_DEVICES();

    const auto sdkType = nativeTypeToDataType<TypeParam>();
    const auto feType = sdkToFrontendDataType(sdkType);
    const auto gpuValidator = createGpuAllCloseValidator(feType);
    const auto cpuValidator = createAllCloseValidator(sdkType);

    const std::vector<int64_t> dims = {2, 3};
    const std::vector<int64_t> strides = {6, 1}; // non-packed gaps
    Tensor<TypeParam> ref(dims, strides);
    Tensor<TypeParam> impl(dims, strides);

    for(int64_t r = 0; r < 2; ++r)
    {
        for(int64_t c = 0; c < 3; ++c)
        {
            const auto val = static_cast<TypeParam>((r + c) % 2 == 0 ? 1 : 0);
            ref(r, c) = val;
            impl(r, c) = val;
        }
    }
    EXPECT_TRUE(gpuValidator->allClose(ref, impl));
    EXPECT_TRUE(cpuValidator->allClose(ref, impl));

    if constexpr(std::is_same_v<TypeParam, bool>)
    {
        // bool has no sentinel: true == true must pass
        ref(1, 2) = true;
        impl(1, 2) = true;
        ref.markHostModified();
        impl.markHostModified();
        EXPECT_TRUE(gpuValidator->allClose(ref, impl));
        EXPECT_TRUE(cpuValidator->allClose(ref, impl));

        impl(1, 2) = false;
        impl.markHostModified();
        EXPECT_FALSE(gpuValidator->allClose(ref, impl));
        EXPECT_FALSE(cpuValidator->allClose(ref, impl));
    }
    else
    {
        // int64_t extreme values and sentinel (INT64_MAX)
        ref(0, 0) = std::numeric_limits<int64_t>::min();
        impl(0, 0) = std::numeric_limits<int64_t>::min();
        ref.markHostModified();
        impl.markHostModified();
        EXPECT_TRUE(gpuValidator->allClose(ref, impl));
        EXPECT_TRUE(cpuValidator->allClose(ref, impl));

        impl(0, 0) = 0;
        impl.markHostModified();
        EXPECT_FALSE(gpuValidator->allClose(ref, impl));
        EXPECT_FALSE(cpuValidator->allClose(ref, impl));

        ref(0, 0) = std::numeric_limits<int64_t>::max();
        impl(0, 0) = std::numeric_limits<int64_t>::max();
        ref.markHostModified();
        impl.markHostModified();
        EXPECT_FALSE(gpuValidator->allClose(ref, impl));
        EXPECT_FALSE(cpuValidator->allClose(ref, impl));
    }
}

// ============================================================================
// Native GPU ALLCLOSE_MATCHING_INFINITIES
// ============================================================================

TEST(TestGpuMatchingInfinitiesValidation, HandlesInfinitiesNanAndTolerance)
{
    SKIP_IF_NO_DEVICES();

    const auto gpuValidator = createGpuAllCloseMatchingInfinitiesValidator(
        hipdnn_frontend::DataType::FLOAT, 0.1f, 0.0f);
    const auto cpuValidator = createAllCloseMatchingInfinitiesValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, 0.1f, 0.0f);

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    struct Case
    {
        float ref;
        float impl;
        bool expected;
    };
    const std::vector<Case> cases = {
        {inf, inf, true},
        {-inf, -inf, true},
        {inf, -inf, false},
        {-inf, inf, false},
        {inf, 1e30f, false},
        {1.0f, -inf, false},
        {nan, nan, false},
        {nan, 1.0f, false},
        {1.0f, 1.05f, true},
        {1.0f, 1.25f, false},
    };

    for(const auto& c : cases)
    {
        Tensor<float> ref({2});
        Tensor<float> impl({2});
        ref.memory().hostData()[0] = c.ref;
        impl.memory().hostData()[0] = c.impl;
        ref.memory().hostData()[1] = 1.0f;
        impl.memory().hostData()[1] = 1.0f;
        EXPECT_EQ(gpuValidator->allClose(ref, impl), c.expected);
        EXPECT_EQ(cpuValidator->allClose(ref, impl), c.expected);
    }

    // FP8_E5M2 infinities
    const auto fp8Gpu = createGpuAllCloseMatchingInfinitiesValidator(
        hipdnn_frontend::DataType::FP8_E5M2, 0.0f, 0.0f);
    Tensor<fp8_e5m2> fp8Ref({2});
    Tensor<fp8_e5m2> fp8Impl({2});
    fp8Ref.memory().hostData()[0] = std::numeric_limits<fp8_e5m2>::infinity();
    fp8Impl.memory().hostData()[0] = std::numeric_limits<fp8_e5m2>::infinity();
    fp8Ref.memory().hostData()[1] = -std::numeric_limits<fp8_e5m2>::infinity();
    fp8Impl.memory().hostData()[1] = -std::numeric_limits<fp8_e5m2>::infinity();
    EXPECT_TRUE(fp8Gpu->allClose(fp8Ref, fp8Impl));

    fp8Impl.memory().hostData()[1] = std::numeric_limits<fp8_e5m2>::infinity();
    fp8Impl.markHostModified();
    EXPECT_FALSE(fp8Gpu->allClose(fp8Ref, fp8Impl));
}

TEST(TestGpuMatchingInfinitiesValidation, ThrowsForIntegralAndUnsetTypes)
{
    for(const auto dt : {hipdnn_frontend::DataType::INT8,
                         hipdnn_frontend::DataType::UINT8,
                         hipdnn_frontend::DataType::INT32,
                         hipdnn_frontend::DataType::INT64,
                         hipdnn_frontend::DataType::BOOLEAN,
                         hipdnn_frontend::DataType::NOT_SET})
    {
        EXPECT_THROW(createGpuAllCloseMatchingInfinitiesValidator(dt, 0.0f, 0.0f),
                     std::runtime_error);
    }
}

// ============================================================================
// Arbitrary strided rank > 8 (rank 9 and 10)
// ============================================================================

TEST(TestGpuStridedHighRankValidation, RankNineAndTenFloatingAndIntegralMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims9 = {2, 1, 2, 1, 2, 1, 2, 1, 2};
    const std::vector<int64_t> strides9 = {32, 16, 8, 8, 4, 4, 2, 2, 1};
    {
        Tensor<float> ref(dims9, strides9);
        Tensor<float> impl(dims9, strides9);
        ASSERT_FALSE(ref.isPacked());
        ref.fillWithValue(1e20f);
        impl.fillWithValue(-1e20f);

        std::vector<int64_t> idx(9, 0);
        for(size_t i = 0; i < ref.elementCount(); ++i)
        {
            const auto val = static_cast<float>(i) * 0.5f;
            ref(idx) = val;
            impl(idx) = val;
            incrementIndices(idx, dims9);
        }
        const GpuFpReferenceValidation<float> gpu(0.0f, 0.0f);
        const CpuFpReferenceValidation<float> cpu(0.0f, 0.0f);
        EXPECT_TRUE(gpu.allClose(ref, impl));
        EXPECT_TRUE(cpu.allClose(ref, impl));

        impl(1, 0, 1, 0, 1, 0, 0, 0, 1) = 999.0f;
        impl.markHostModified();
        EXPECT_FALSE(gpu.allClose(ref, impl));
        EXPECT_FALSE(cpu.allClose(ref, impl));
    }

    const std::vector<int64_t> dims10 = {2, 1, 2, 1, 2, 1, 2, 1, 2, 1};
    const std::vector<int64_t> strides10 = {64, 32, 16, 16, 8, 8, 4, 4, 2, 1};
    {
        Tensor<int32_t> ref(dims10, strides10);
        Tensor<int32_t> impl(dims10, strides10);
        ASSERT_FALSE(ref.isPacked());
        ref.fillWithValue(9999);
        impl.fillWithValue(-9999);

        std::vector<int64_t> idx(10, 0);
        for(size_t i = 0; i < ref.elementCount(); ++i)
        {
            const auto val = static_cast<int32_t>(i);
            ref(idx) = val;
            impl(idx) = val;
            incrementIndices(idx, dims10);
        }
        const GpuIntReferenceValidation<int32_t> gpu;
        const CpuIntReferenceValidation<int32_t> cpu;
        EXPECT_TRUE(gpu.allClose(ref, impl));
        EXPECT_TRUE(cpu.allClose(ref, impl));

        impl(1, 0, 0, 0, 1, 0, 1, 0, 1, 0) = -1;
        impl.markHostModified();
        EXPECT_FALSE(gpu.allClose(ref, impl));
        EXPECT_FALSE(cpu.allClose(ref, impl));
    }
}

// ============================================================================
// Top-N mismatch diagnostics
// ============================================================================

namespace
{

class ScopedErrorLogCapture
{
public:
    ScopedErrorLogCapture()
        : _lock(captureMutex())
        , _prevCallback(
              hipdnn_data_sdk::logging::detail::getGlobalCallback().load(std::memory_order_acquire))
        , _prevLevel(hipdnn_data_sdk::logging::getLogLevel())
    {
        activeMessages() = &_messages;
        hipdnn_data_sdk::logging::setLogLevel(HIPDNN_SEV_ERROR);
        hipdnn_data_sdk::logging::registerLoggingCallback(&callback);
    }

    ~ScopedErrorLogCapture()
    {
        hipdnn_data_sdk::logging::registerLoggingCallback(_prevCallback);
        hipdnn_data_sdk::logging::setLogLevel(_prevLevel);
        activeMessages() = nullptr;
    }

    ScopedErrorLogCapture(const ScopedErrorLogCapture&) = delete;
    ScopedErrorLogCapture& operator=(const ScopedErrorLogCapture&) = delete;

    const std::vector<std::string>& messages() const
    {
        return _messages;
    }

private:
    static void callback(hipdnnSeverity_t severity, const char* message)
    {
        if(severity == HIPDNN_SEV_ERROR && message != nullptr && activeMessages() != nullptr)
        {
            activeMessages()->emplace_back(message);
        }
    }

    static std::mutex& captureMutex()
    {
        static std::mutex s_mutex;
        return s_mutex;
    }

    static std::vector<std::string>*& activeMessages()
    {
        static std::vector<std::string>* s_activeMessages = nullptr;
        return s_activeMessages;
    }

    std::unique_lock<std::mutex> _lock;
    hipdnnCallback_t _prevCallback;
    hipdnnSeverity_t _prevLevel;
    std::vector<std::string> _messages;
};

} // namespace

TEST(TestGpuMismatchDiagnostics, PassingTensorsEmitZeroErrorLogs)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({4, 4});
    Tensor<float> impl({4, 4});
    ref.fillWithValue(1.0f);
    impl.fillWithValue(1.0f);

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(ref, impl));
    EXPECT_TRUE(capture.messages().empty());
}

TEST(TestGpuMismatchDiagnostics, ZeroCapSuppressesErrorLogsOnFailure)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({4});
    Tensor<float> impl({4});
    ref.fillWithValue(1.0f);
    impl.fillWithValue(5.0f);

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> fpValidator(
        0.0f, 0.0f, MatchingInfinities::REJECTED, /*maxMismatchesToReport=*/0);
    EXPECT_FALSE(fpValidator.allClose(ref, impl));
    EXPECT_TRUE(capture.messages().empty());

    Tensor<int32_t> iRef({4});
    Tensor<int32_t> iImpl({4});
    iRef.fillWithValue(1);
    iImpl.fillWithValue(5);
    const GpuIntReferenceValidation<int32_t> intValidator(/*maxMismatchesToReport=*/0);
    EXPECT_FALSE(intValidator.allClose(iRef, iImpl));
    EXPECT_TRUE(capture.messages().empty());
}

TEST(TestGpuMismatchDiagnostics, IndicesValuesOrderingAndTruncationAreLogged)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({2, 4});
    Tensor<float> impl({2, 4});
    ref.fillWithValue(0.0f);
    impl.fillWithValue(0.0f);

    // 5 mismatches with distinct diffs:
    // (0,1): diff=1.0, (0,3): diff=5.0, (1,0): diff=2.0, (1,2): diff=9.0, (1,3): diff=3.0
    impl.setHostValue(1.0f, 0, 1);
    impl.setHostValue(5.0f, 0, 3);
    impl.setHostValue(2.0f, 1, 0);
    impl.setHostValue(9.0f, 1, 2);
    impl.setHostValue(3.0f, 1, 3);

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> validator(
        0.0f, 0.0f, MatchingInfinities::REJECTED, /*maxMismatchesToReport=*/3);
    EXPECT_FALSE(validator.allClose(ref, impl));

    const auto& msgs = capture.messages();
    ASSERT_EQ(msgs.size(), 4u);
    EXPECT_NE(msgs[0].find("[1, 2]"), std::string::npos) << msgs[0];
    EXPECT_NE(msgs[0].find("absolute difference = 9"), std::string::npos) << msgs[0];
    EXPECT_NE(msgs[1].find("[0, 3]"), std::string::npos) << msgs[1];
    EXPECT_NE(msgs[1].find("absolute difference = 5"), std::string::npos) << msgs[1];
    EXPECT_NE(msgs[2].find("[1, 3]"), std::string::npos) << msgs[2];
    EXPECT_NE(msgs[2].find("absolute difference = 3"), std::string::npos) << msgs[2];
    EXPECT_NE(msgs[3].find("Showing top 3 of 5 total mismatches."), std::string::npos) << msgs[3];
}

TEST(TestGpuMismatchDiagnostics, NanAndInfArePrioritizedAboveFiniteDifferences)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({2, 2});
    Tensor<float> impl({2, 2});
    ref.fillWithValue(0.0f);
    impl.fillWithValue(0.0f);

    impl.setHostValue(1000.0f, 0, 0);
    impl.setHostValue(std::numeric_limits<float>::quiet_NaN(), 1, 1);

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> validator(
        0.0f, 0.0f, MatchingInfinities::REJECTED, /*maxMismatchesToReport=*/1);
    EXPECT_FALSE(validator.allClose(ref, impl));

    const auto& msgs = capture.messages();
    ASSERT_EQ(msgs.size(), 2u);
    EXPECT_NE(msgs[0].find("NaN or Inf detected at indices [1, 1]"), std::string::npos) << msgs[0];
    EXPECT_NE(msgs[1].find("Showing top 1 of 2 total mismatches."), std::string::npos) << msgs[1];
}

TEST(TestGpuMismatchDiagnostics, IntegralValueAndSentinelMismatchesAreLogged)
{
    SKIP_IF_NO_DEVICES();

    // 64-bit signed extreme difference + sentinel
    {
        Tensor<int64_t> ref({2, 2});
        Tensor<int64_t> impl({2, 2});
        ref.fillWithValue(0);
        impl.fillWithValue(0);

        ref(0, 1) = std::numeric_limits<int64_t>::min();
        impl(0, 1) = 1;
        impl(1, 0) = std::numeric_limits<int64_t>::max(); // sentinel

        const ScopedErrorLogCapture capture;
        const GpuIntReferenceValidation<int64_t> validator(/*maxMismatchesToReport=*/5);
        EXPECT_FALSE(validator.allClose(ref, impl));

        const auto& msgs = capture.messages();
        ASSERT_EQ(msgs.size(), 2u);
        EXPECT_NE(msgs[0].find("Sentinel value detected at indices [1, 0]"), std::string::npos)
            << msgs[0];
        EXPECT_NE(msgs[1].find("Validation failed for integer values at indices [0, 1]"),
                  std::string::npos)
            << msgs[1];
        EXPECT_NE(msgs[1].find("absolute difference = 9223372036854775809"), std::string::npos)
            << msgs[1];
    }

    // Logical flag mismatch
    {
        Tensor<bool> ref({3});
        Tensor<bool> impl({3});
        ref.fillWithValue(false);
        impl.fillWithValue(false);
        impl(2) = true;

        const ScopedErrorLogCapture capture;
        const GpuIntReferenceValidation<bool> validator(/*maxMismatchesToReport=*/5);
        EXPECT_FALSE(validator.allClose(ref, impl));

        const auto& msgs = capture.messages();
        ASSERT_EQ(msgs.size(), 1u);
        EXPECT_NE(msgs[0].find("Validation failed for integer values at indices [2]"),
                  std::string::npos)
            << msgs[0];
        EXPECT_NE(msgs[0].find("absolute difference = 1"), std::string::npos) << msgs[0];
    }
}

TEST(TestGpuMismatchDiagnostics, HighRankStridedMismatchLogsExactCoordinates)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims9 = {2, 1, 2, 1, 2, 1, 2, 1, 2};
    const std::vector<int64_t> strides9 = {32, 16, 8, 8, 4, 4, 2, 2, 1};
    Tensor<float> ref(dims9, strides9);
    Tensor<float> impl(dims9, strides9);
    ref.fillWithValue(0.0f);
    impl.fillWithValue(0.0f);

    impl(1, 0, 1, 0, 0, 0, 1, 0, 1) = 7.5f;

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    EXPECT_FALSE(validator.allClose(ref, impl));

    const auto& msgs = capture.messages();
    ASSERT_EQ(msgs.size(), 1u);
    EXPECT_NE(msgs[0].find("[1, 0, 1, 0, 0, 0, 1, 0, 1]"), std::string::npos) << msgs[0];
}

TEST(TestGpuMismatchDiagnostics, LargeTensorSurfacesWorstMismatchFromLastBlock)
{
    SKIP_IF_NO_DEVICES();

    // 5000 elements (> 4096 record cap): every element differs by 1.0 except the final
    // element (in the last block), which differs by 42.0.
    constexpr int64_t N = 5000;
    Tensor<float> ref({N});
    Tensor<float> impl({N});
    ref.fillWithValue(0.0f);
    impl.fillWithValue(1.0f);
    impl.setHostValue(42.0f, N - 1);

    const ScopedErrorLogCapture capture;
    const GpuFpReferenceValidation<float> validator(
        0.0f, 0.0f, MatchingInfinities::REJECTED, /*maxMismatchesToReport=*/2);
    EXPECT_FALSE(validator.allClose(ref, impl));

    const auto& msgs = capture.messages();
    ASSERT_EQ(msgs.size(), 3u);
    EXPECT_NE(msgs[0].find("[4999]"), std::string::npos) << msgs[0];
    EXPECT_NE(msgs[0].find("absolute difference = 42"), std::string::npos) << msgs[0];
    EXPECT_NE(msgs[2].find("Showing top 2 of 5000 total mismatches."), std::string::npos)
        << msgs[2];
}

TEST(TestGpuGridStrideValidation, ExactTailMismatchPastMaxGridBlocksIsDetected)
{
    SKIP_IF_NO_DEVICES();

    // 16,777,217 > 65535 * 256 (16,776,960): final index is only reached on wrap iteration 2.
    constexpr int64_t ELEMENT_COUNT = 16777217;
    Tensor<int8_t> ref({ELEMENT_COUNT});
    Tensor<int8_t> impl({ELEMENT_COUNT});
    ref.fillWithValue(int8_t{1});
    impl.fillWithValue(int8_t{1});

    const GpuIntReferenceValidation<int8_t> validator(/*maxMismatchesToReport=*/5);
    EXPECT_TRUE(validator.allClose(ref, impl));

    impl.memory().hostData()[ELEMENT_COUNT - 1] = int8_t{7};
    impl.markHostModified();

    const ScopedErrorLogCapture capture;
    EXPECT_FALSE(validator.allClose(ref, impl));
    const auto& msgs = capture.messages();
    ASSERT_FALSE(msgs.empty());
    EXPECT_NE(msgs[0].find("[16777216]"), std::string::npos) << msgs[0];
}

TEST(TestGpuGridStrideValidation, AllCloseTailMismatchPastMaxGridBlocksIsDetected)
{
    SKIP_IF_NO_DEVICES();

    // 16,777,217 > 65535 * 256 (16,776,960): final index is only reached on wrap iteration 2.
    constexpr int64_t ELEMENT_COUNT = 16777217;
    Tensor<fp8_e4m3> ref({ELEMENT_COUNT});
    Tensor<fp8_e4m3> impl({ELEMENT_COUNT});
    ref.fillWithValue(fp8_e4m3(1.0f));
    impl.fillWithValue(fp8_e4m3(1.0f));

    const GpuFpReferenceValidation<fp8_e4m3> validator(
        0.0f, 0.0f, MatchingInfinities::REJECTED, /*maxMismatchesToReport=*/5);
    EXPECT_TRUE(validator.allClose(ref, impl));

    impl.memory().hostData()[ELEMENT_COUNT - 1] = fp8_e4m3(4.0f);
    impl.markHostModified();

    const ScopedErrorLogCapture capture;
    EXPECT_FALSE(validator.allClose(ref, impl));
    const auto& msgs = capture.messages();
    ASSERT_FALSE(msgs.empty());
    EXPECT_NE(msgs[0].find("[16777216]"), std::string::npos) << msgs[0];
}

} // namespace
