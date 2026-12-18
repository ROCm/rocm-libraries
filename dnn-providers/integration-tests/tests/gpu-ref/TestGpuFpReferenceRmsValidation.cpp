// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMiopenRmsValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <hipdnn-gpu-ref/GpuFpReferenceRmsValidation.hpp>
#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <cstdint>
#include <limits>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref;

namespace
{

template <typename T>
void fill(Tensor<T>& tensor, float value)
{
    auto* host = tensor.memory().hostData();
    for(size_t i = 0; i < tensor.memory().count(); ++i)
    {
        host[i] = static_cast<T>(value);
    }
}

template <typename T>
class TestGpuFpReferenceRmsValidation : public ::testing::Test
{
};

using RmsTypes = ::testing::Types<float, half, bfloat16, double>;
TYPED_TEST_SUITE(TestGpuFpReferenceRmsValidation, RmsTypes, );

// One element drifts by 0.5 on a tensor of ones: relative RMS is
// 0.5 / (sqrt(32) * 1.5) ~= 0.0589. Both sites must land on the same side of a
// threshold either way, and it must be the right side.
TYPED_TEST(TestGpuFpReferenceRmsValidation, AgreesWithCpuOnBothSidesOfTheThreshold)
{
    SKIP_IF_NO_DEVICES();

    Tensor<TypeParam> ref({4, 8});
    Tensor<TypeParam> impl({4, 8});
    fill(ref, 1.0f);
    fill(impl, 1.0f);
    impl.memory().hostData()[0] = static_cast<TypeParam>(1.5f);

    for(const float threshold : {0.05f, 0.07f})
    {
        const bool expected = threshold > 0.0589f;
        const GpuFpReferenceRmsValidation<TypeParam> gpu(threshold);
        const CpuFpReferenceMiopenRmsValidation<TypeParam> cpu(static_cast<TypeParam>(threshold));

        EXPECT_EQ(gpu.allClose(ref, impl), expected) << "threshold " << threshold;
        EXPECT_EQ(cpu.allClose(ref, impl), expected) << "threshold " << threshold;
    }
}

// 64K elements is 256 blocks. The only drift sits in the last one, so both the sum and
// the maximum magnitude have to survive the cross-block fold: relative RMS is
// 1 / (sqrt(65536) * 2) ~= 1.953e-3. Losing the last block's sum passes 1.9e-3; losing
// its maximum (2.0 -> 1.0) doubles the ratio and fails 2.0e-3.
TEST(TestGpuFpReferenceRmsValidationReduction, EveryBlockContributesSumAndMaximum)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({64, 32, 32});
    Tensor<float> impl({64, 32, 32});
    fill(ref, 1.0f);
    fill(impl, 1.0f);
    impl.memory().hostData()[impl.elementCount() - 1] = 2.0f;

    EXPECT_FALSE(GpuFpReferenceRmsValidation<float>(1.9e-3f).allClose(ref, impl));
    EXPECT_TRUE(GpuFpReferenceRmsValidation<float>(2.0e-3f).allClose(ref, impl));
}

// An unwritten output element is still the NaN sentinel. No tolerance may excuse it,
// wherever in the tensor it sits.
TEST(TestGpuFpReferenceRmsValidationReduction, NanAnywhereFails)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> ref({64, 32, 32});
    Tensor<float> impl({64, 32, 32});
    fill(ref, 1.0f);
    fill(impl, 1.0f);
    impl.memory().hostData()[impl.elementCount() - 1] = std::numeric_limits<float>::quiet_NaN();

    EXPECT_FALSE(GpuFpReferenceRmsValidation<float>(1e30f).allClose(ref, impl));
}

TEST(TestGpuFpReferenceRmsValidationReduction, TailMismatchPastMaxGridBlocksIsDetected)
{
    SKIP_IF_NO_DEVICES();

    // 16,777,217 > 65535 * 256 (16,776,960): final index is only reached on wrap iteration 2.
    constexpr int64_t ELEMENT_COUNT = 16777217;
    Tensor<fp8_e4m3> ref({ELEMENT_COUNT});
    Tensor<fp8_e4m3> impl({ELEMENT_COUNT});
    fill(ref, 1.0f);
    fill(impl, 1.0f);

    EXPECT_TRUE(GpuFpReferenceRmsValidation<fp8_e4m3>(0.0f).allClose(ref, impl));

    impl.memory().hostData()[ELEMENT_COUNT - 1] = static_cast<fp8_e4m3>(4.0f);
    impl.markHostModified();

    EXPECT_FALSE(GpuFpReferenceRmsValidation<fp8_e4m3>(1e-4f).allClose(ref, impl));
}

// Strided tensors: only logical elements count. The padding between N slices holds
// values that would dominate the ratio if the kernel walked the buffer linearly.
TEST(TestGpuFpReferenceRmsValidationReduction, StridedPaddingIsNotCompared)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> strides = {120, 20, 5, 1};
    Tensor<float> ref(dims, strides);
    Tensor<float> impl(dims, strides);
    ASSERT_FALSE(ref.isPacked());

    fill(ref, 1e30f);
    fill(impl, -1e30f);
    for(int64_t n = 0; n < dims[0]; ++n)
    {
        for(int64_t c = 0; c < dims[1]; ++c)
        {
            for(int64_t h = 0; h < dims[2]; ++h)
            {
                for(int64_t w = 0; w < dims[3]; ++w)
                {
                    ref(n, c, h, w) = 1.0f;
                    impl(n, c, h, w) = 1.0f;
                }
            }
        }
    }

    EXPECT_TRUE(GpuFpReferenceRmsValidation<float>(0.0f).allClose(ref, impl));
}

// ============================================================================
// FP8 RMS parity with CPU (unrounded float tolerance)
// ============================================================================

template <typename T>
class TestGpuFpReferenceRmsEightBitValidation : public ::testing::Test
{
};

using RmsEightBitTypes = ::testing::Types<fp8_e4m3, fp8_e4m3_fnuz, fp8_e5m2, fp8_e5m2_fnuz>;
TYPED_TEST_SUITE(TestGpuFpReferenceRmsEightBitValidation, RmsEightBitTypes, );

TYPED_TEST(TestGpuFpReferenceRmsEightBitValidation, AgreesWithCpuUsingUnroundedThreshold)
{
    SKIP_IF_NO_DEVICES();

    const auto dataType = hipdnn_test_sdk::utilities::nativeTypeToDataType<TypeParam>();
    const auto feType = hipdnn_test_sdk::utilities::sdkToFrontendDataType(dataType);

    // 42 elements of 1.0, one element 1.25 (exact in all 4 FP8 formats) -> relative RMS ~= 0.030861.
    Tensor<TypeParam> ref({42});
    Tensor<TypeParam> impl({42});
    fill(ref, 1.0f);
    fill(impl, 1.0f);
    impl.memory().hostData()[0] = static_cast<TypeParam>(1.25f);

    for(const float threshold : {0.0305f, 0.0310f})
    {
        const bool expected = threshold > 0.030861f;
        const auto gpu = createGpuRmsValidator(feType, threshold);
        const auto cpu = createRmsValidator(dataType, threshold);
        EXPECT_EQ(gpu->allClose(ref, impl), expected) << "threshold " << threshold;
        EXPECT_EQ(cpu->allClose(ref, impl), expected) << "threshold " << threshold;
    }

    // NaN fails on both sites
    impl.memory().hostData()[41] = std::numeric_limits<TypeParam>::quiet_NaN();
    impl.markHostModified();
    EXPECT_FALSE(createGpuRmsValidator(feType, 10.0f)->allClose(ref, impl));
    EXPECT_FALSE(createRmsValidator(dataType, 10.0f)->allClose(ref, impl));
}

// ============================================================================
// Arbitrary strided rank > 8 RMS validation
// ============================================================================

TEST(TestGpuFpReferenceRmsValidationHighRank, RankNineAndTenStridedAgreeWithCpu)
{
    SKIP_IF_NO_DEVICES();

    // Rank 9 non-packed strides (outermost stride doubled to create gaps)
    const std::vector<int64_t> dims9 = {2, 1, 2, 1, 2, 1, 2, 1, 2};
    const std::vector<int64_t> strides9 = {32, 16, 8, 8, 4, 4, 2, 2, 1};
    Tensor<float> ref9(dims9, strides9);
    Tensor<float> impl9(dims9, strides9);
    ASSERT_FALSE(ref9.isPacked());

    fill(ref9, 1e30f);
    fill(impl9, -1e30f);
    std::vector<int64_t> idx9(9, 0);
    for(size_t i = 0; i < ref9.elementCount(); ++i)
    {
        ref9(idx9) = 1.0f;
        impl9(idx9) = 1.0f;
        for(size_t d = 9; d-- > 0;)
        {
            if(++idx9[d] < dims9[d])
            {
                break;
            }
            idx9[d] = 0;
        }
    }
    EXPECT_TRUE(GpuFpReferenceRmsValidation<float>(0.0f).allClose(ref9, impl9));
    EXPECT_TRUE(CpuFpReferenceMiopenRmsValidation<float>(0.0f).allClose(ref9, impl9));

    impl9(1, 0, 1, 0, 1, 0, 1, 0, 1) = 2.0f;
    impl9.markHostModified();
    EXPECT_FALSE(GpuFpReferenceRmsValidation<float>(1e-4f).allClose(ref9, impl9));
    EXPECT_FALSE(CpuFpReferenceMiopenRmsValidation<float>(1e-4f).allClose(ref9, impl9));

    // Rank 10 non-packed strides
    const std::vector<int64_t> dims10 = {2, 1, 2, 1, 2, 1, 2, 1, 2, 1};
    const std::vector<int64_t> strides10 = {64, 32, 16, 16, 8, 8, 4, 4, 2, 1};
    Tensor<float> ref10(dims10, strides10);
    Tensor<float> impl10(dims10, strides10);
    ASSERT_FALSE(ref10.isPacked());

    fill(ref10, 1e30f);
    fill(impl10, -1e30f);
    std::vector<int64_t> idx10(10, 0);
    for(size_t i = 0; i < ref10.elementCount(); ++i)
    {
        ref10(idx10) = 1.0f;
        impl10(idx10) = 1.0f;
        for(size_t d = 10; d-- > 0;)
        {
            if(++idx10[d] < dims10[d])
            {
                break;
            }
            idx10[d] = 0;
        }
    }
    EXPECT_TRUE(GpuFpReferenceRmsValidation<float>(0.0f).allClose(ref10, impl10));
    impl10(1, 0, 0, 0, 1, 0, 0, 0, 1, 0) = 3.0f;
    impl10.markHostModified();
    EXPECT_FALSE(GpuFpReferenceRmsValidation<float>(1e-4f).allClose(ref10, impl10));
}

} // namespace
