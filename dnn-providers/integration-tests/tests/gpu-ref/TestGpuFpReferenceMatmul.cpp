// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuMatmulRefTestFixture.hpp"
#include "MatmulShapeCatalog.hpp"
#include "QuickCases.hpp"
#include "hipdnn-gpu-ref/GpuFpReferenceMatmul.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMatmul.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <stdexcept>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::matmul;
using namespace hipdnn_gpu_ref;
using namespace gpu_matmul_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// --- Valid configurations ---

TEST(TestGpuMatmulRefValidation, AcceptsValidParams2D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({3, 2});
    Tensor<float> b({2, 3});
    Tensor<float> c({3, 3});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

TEST(TestGpuMatmulRefValidation, AcceptsValidParams3D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({5, 3, 2});
    Tensor<float> b({5, 2, 3});
    Tensor<float> c({5, 3, 3});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

TEST(TestGpuMatmulRefValidation, AcceptsValidParams4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({3, 2, 3, 2});
    Tensor<float> b({3, 2, 2, 3});
    Tensor<float> c({3, 2, 3, 3});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

TEST(TestGpuMatmulRefValidation, AcceptsValidParams5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({5, 3, 2, 3, 2});
    Tensor<float> b({5, 3, 2, 2, 3});
    Tensor<float> c({5, 3, 2, 3, 3});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

TEST(TestGpuMatmulRefValidation, AcceptsValidBroadcast5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({1, 2, 3, 3, 2});
    Tensor<float> b({7, 6, 6, 2, 3});
    Tensor<float> c({7, 6, 6, 3, 3});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

TEST(TestGpuMatmulRefValidation, AcceptsValidBroadcastStrangeLayouts5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({1, 2, 3, 3, 2}, {256, 1, 16, 3, 64});
    Tensor<float> b({7, 6, 6, 2, 3}, {1, 42, 512, 21, 7});
    Tensor<float> c({7, 6, 6, 3, 3}, {1, 7, 42, 252, 756});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c));
}

// --- validateConsistentDimensions() throw paths ---

TEST(TestGpuMatmulRefValidation, ThrowsOnInputRankTooSmall)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2});
    Tensor<float> b({2});
    Tensor<float> c({2});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, AcceptsRankSixAndSevenMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const unsigned int seed = getGlobalTestSeed();

    // Rank 6 with batch broadcast
    {
        const std::vector<int64_t> aDims = {2, 1, 3, 2, 5, 7};
        const std::vector<int64_t> bDims = {2, 3, 1, 2, 7, 4};
        const std::vector<int64_t> cDims = {2, 3, 3, 2, 5, 4};
        Tensor<float> a(aDims);
        Tensor<float> b(bDims);
        Tensor<float> cCpu(cDims);
        Tensor<float> cGpu(cDims);
        fillWithRandomValues(a, -1.0f, 1.0f, seed);
        fillWithRandomValues(b, -1.0f, 1.0f, seed + 1);
        a.memory().hostData();
        b.memory().hostData();

        CpuFpReferenceMatmul::matmul<float, float, float>(a, b, cCpu);
        GpuFpReferenceMatmul::matmul<float, float, float>(a, b, cGpu);
        assertAllClose(cCpu, cGpu, getTolerance<float>(), "C_rank6");
    }

    // Rank 7 with transposed / non-packed strides
    {
        const std::vector<int64_t> aDims = {2, 2, 1, 2, 2, 4, 6};
        const std::vector<int64_t> bDims = {2, 1, 3, 2, 2, 6, 5};
        const std::vector<int64_t> cDims = {2, 2, 3, 2, 2, 4, 5};
        // Swap last two dims' strides on A and B, and permute batch strides on C
        Tensor<float> a(aDims, {192, 96, 96, 48, 24, 1, 4});
        Tensor<float> b(bDims, {360, 360, 120, 60, 30, 1, 6});
        Tensor<float> cCpu(cDims, {480, 240, 20, 120, 60, 5, 1});
        Tensor<float> cGpu(cDims, {480, 240, 20, 120, 60, 5, 1});
        fillWithRandomValues(a, -1.0f, 1.0f, seed + 2);
        fillWithRandomValues(b, -1.0f, 1.0f, seed + 3);
        a.memory().hostData();
        b.memory().hostData();

        CpuFpReferenceMatmul::matmul<float, float, float>(a, b, cCpu);
        GpuFpReferenceMatmul::matmul<float, float, float>(a, b, cGpu);
        assertAllClose(cCpu, cGpu, getTolerance<float>(), "C_rank7");
    }
}

TEST(TestGpuMatmulRefValidation, AcceptsLargeBatchGridStrideMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    // 256 * 257 = 65792 > 65535 (hardware 16-bit gridDim.z limit)
    const std::vector<int64_t> aDims = {256, 257, 2, 3};
    const std::vector<int64_t> bDims = {256, 1, 3, 2};
    const std::vector<int64_t> cDims = {256, 257, 2, 2};

    Tensor<float> a(aDims);
    Tensor<float> b(bDims);
    Tensor<float> cCpu(cDims);
    Tensor<float> cGpu(cDims);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(a, -1.0f, 1.0f, seed);
    fillWithRandomValues(b, -1.0f, 1.0f, seed + 1);
    a.memory().hostData();
    b.memory().hostData();

    CpuFpReferenceMatmul::matmul<float, float, float>(a, b, cCpu);
    GpuFpReferenceMatmul::matmul<float, float, float>(a, b, cGpu);
    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C_large_batch");
}

TEST(TestGpuMatmulRefValidation, AcceptsLargeMExceedingMaxGridXMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    // 2097153 = 65536 * 32 + 1 -> 65537 M-tiles > 65535 gridDim.x hardware limit
    constexpr int64_t M = 2097153;
    Tensor<float> a({M, 1});
    Tensor<float> b({1, 1});
    Tensor<float> cCpu({M, 1});
    Tensor<float> cGpu({M, 1});

    auto* aHost = a.memory().hostData();
    for(int64_t i = 0; i < M; ++i)
    {
        aHost[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    }
    a.memory().markHostModified();
    b.memory().hostData()[0] = 1.5f;
    b.memory().markHostModified();

    CpuFpReferenceMatmul::matmul<float, float, float>(a, b, cCpu);
    GpuFpReferenceMatmul::matmul<float, float, float>(a, b, cGpu);
    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C_large_m");
}

TEST(TestGpuMatmulRefValidation, AcceptsLargeNExceedingMaxGridYMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    // 2097153 = 65536 * 32 + 1 -> 65537 N-tiles > 65535 gridDim.y hardware limit
    constexpr int64_t N = 2097153;
    Tensor<float> a({1, 1});
    Tensor<float> b({1, N});
    Tensor<float> cCpu({1, N});
    Tensor<float> cGpu({1, N});

    a.memory().hostData()[0] = 1.5f;
    a.memory().markHostModified();
    auto* bHost = b.memory().hostData();
    for(int64_t i = 0; i < N; ++i)
    {
        bHost[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    }
    b.memory().markHostModified();

    CpuFpReferenceMatmul::matmul<float, float, float>(a, b, cCpu);
    GpuFpReferenceMatmul::matmul<float, float, float>(a, b, cGpu);
    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C_large_n");
}

TEST(TestGpuMatmulRefValidation, ThrowsOnInputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({3, 2});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({2, 3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnOutputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 2});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnZeroBatchDimensions)
{
    SKIP_IF_NO_DEVICES();
    ShallowTensor<float> a(nullptr, {0, 3, 2}, {6, 2, 1});
    ShallowTensor<float> b(nullptr, {0, 2, 3}, {6, 3, 1});
    ShallowTensor<float> c(nullptr, {2, 3, 3}, {9, 3, 1});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnZeroMatrixDimensions)
{
    SKIP_IF_NO_DEVICES();
    ShallowTensor<float> a(nullptr, {2, 0, 2}, {0, 2, 1});
    ShallowTensor<float> b(nullptr, {2, 2, 3}, {6, 3, 1});
    ShallowTensor<float> c(nullptr, {2, 0, 3}, {0, 3, 1});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnBatchMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 2});
    Tensor<float> b({3, 2, 3});
    Tensor<float> c({2, 3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsInvalidBroadcast)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 5, 3, 2});
    Tensor<float> b({3, 5, 7, 2, 3});
    Tensor<float> c({3, 5, 7, 3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsKMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 5});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({2, 3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnCBatchDimsMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 2});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({4, 3, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnCMMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 2});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({2, 5, 3});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

TEST(TestGpuMatmulRefValidation, ThrowsOnCNMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> a({2, 3, 2});
    Tensor<float> b({2, 2, 3});
    Tensor<float> c({2, 3, 5});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul<float>(a, b, c), std::invalid_argument);
}

// --- Mixed type tests ---

TEST(TestGpuMatmulRefValidation, HalfAFloatBFloatC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> aTensor({2, 3, 2});
    Tensor<float> bTensor({2, 2, 3});
    Tensor<float> cCpu({2, 3, 3});
    Tensor<float> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(aTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(bTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<HalfType, float, float>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<HalfType, float, float>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C");
}

TEST(TestGpuMatmulRefValidation, HalfAFloatBHalfC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> aTensor({2, 3, 2});
    Tensor<float> bTensor({2, 2, 3});
    Tensor<HalfType> cCpu({2, 3, 3});
    Tensor<HalfType> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(aTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(bTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<HalfType, float, HalfType>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<HalfType, float, HalfType>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<HalfType>(), "C");
}

TEST(TestGpuMatmulRefValidation, HalfAHalfBFloatC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> aTensor({2, 3, 2});
    Tensor<HalfType> bTensor({2, 2, 3});
    Tensor<float> cCpu({2, 3, 3});
    Tensor<float> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(aTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        bTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<HalfType, HalfType, float>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<HalfType, HalfType, float>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C");
}

TEST(TestGpuMatmulRefValidation, FloatAFloatBHalfC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> aTensor({2, 3, 2});
    Tensor<float> bTensor({2, 2, 3});
    Tensor<HalfType> cCpu({2, 3, 3});
    Tensor<HalfType> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(aTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(bTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<float, float, HalfType>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<float, float, HalfType>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<HalfType>(), "C");
}

TEST(TestGpuMatmulRefValidation, HalfAHalfBHalfC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> aTensor({2, 3, 2});
    Tensor<HalfType> bTensor({2, 2, 3});
    Tensor<HalfType> cCpu({2, 3, 3});
    Tensor<HalfType> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(aTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        bTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<HalfType, HalfType, HalfType>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<HalfType, HalfType, HalfType>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<HalfType>(), "C");
}

TEST(TestGpuMatmulRefValidation, BfloatABfloatBFloatC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> aTensor({2, 3, 2});
    Tensor<BFloat16Type> bTensor({2, 2, 3});
    Tensor<float> cCpu({2, 3, 3});
    Tensor<float> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        aTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        bTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<BFloat16Type, BFloat16Type, float>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<BFloat16Type, BFloat16Type, float>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<float>(), "C");
}

TEST(TestGpuMatmulRefValidation, BFloat16AHalfBBfloatC)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> aTensor({2, 3, 2});
    Tensor<HalfType> bTensor({2, 2, 3});
    Tensor<BFloat16Type> cCpu({2, 3, 3});
    Tensor<BFloat16Type> cGpu({2, 3, 3});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        aTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        bTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    GpuFpReferenceMatmul::matmul<BFloat16Type, HalfType, BFloat16Type>(aTensor, bTensor, cGpu);

    CpuFpReferenceMatmul::matmul<BFloat16Type, HalfType, BFloat16Type>(aTensor, bTensor, cCpu);

    assertAllClose(cCpu, cGpu, getTolerance<BFloat16Type>(), "C");
}

// --- Test suite instantiations ---

using TestGpuMatmulRefPureFp32 = MatmulPureShapeSuite<float>;
using TestGpuMatmulRefPureFp16 = MatmulPureShapeSuite<HalfType>;
using TestGpuMatmulRefPureBfp16 = MatmulPureShapeSuite<BFloat16Type>;
using TestGpuMatmulRefMixedFp16 = MatmulMixedShapeSuite<HalfType>;
using TestGpuMatmulRefMixedBfp16 = MatmulMixedShapeSuite<BFloat16Type>;
using TestGpuMatmulRefUpcastFp16 = MatmulUpcastShapeSuite<HalfType>;
using TestGpuMatmulRefUpcastBfp16 = MatmulUpcastShapeSuite<BFloat16Type>;

TEST_P(TestGpuMatmulRefPureFp32, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefPureFp16, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefPureBfp16, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefMixedFp16, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefMixedBfp16, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefUpcastFp16, MatchesCpuRef)
{
    this->runMatmulTest();
}
TEST_P(TestGpuMatmulRefUpcastBfp16, MatchesCpuRef)
{
    this->runMatmulTest();
}

// ========
// 2D tests
// ========

INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuMatmulRefPureFp32,
                         ::testing::ValuesIn(quickCase(getMatmulSmallTestCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefPureFp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefPureBfp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefMixedFp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefMixedBfp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefUpcastFp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefUpcastBfp16,
                         ::testing::ValuesIn(getMatmulSmallTestCases()));

// Medium shapes are fp32-only: dtype enters only via per-element load/store conversion (P1);
// reduced-precision and mixed types are covered by the standard tier's small-shape run. The fp32
// fixture runs the small cases followed by the medium cases in one instantiation.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuMatmulRefPureFp32,
                         ::testing::ValuesIn(concatCases(getMatmulSmallTestCases(),
                                                         getMatmulMediumTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuMatmulRefPureFp32,
                         ::testing::ValuesIn(getMatmulLargeTestCases()));

// ============================================================================
// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*TestGpuMatmulRefEdgeCaseValidation* flags.
// ============================================================================

namespace
{

int64_t getMaxMatrixMForCurrentDevice()
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
    {
        // No devices available, return a default value to skip the tests.
        return 1;
    }

    int deviceId = 0;
    EXPECT_EQ(hipGetDevice(&deviceId), hipSuccess);

    hipDeviceProp_t props{};
    EXPECT_EQ(hipGetDeviceProperties(&props, deviceId), hipSuccess);

    return static_cast<int64_t>(GpuFpReferenceMatmul::TILE_SIZE)
           * static_cast<int64_t>(props.maxGridSize[0]);
}

int64_t getMaxMatrixNForCurrentDevice()
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
    {
        // No devices available, return a default value to skip the tests.
        return 1;
    }

    int deviceId = 0;
    EXPECT_EQ(hipGetDevice(&deviceId), hipSuccess);

    hipDeviceProp_t props{};
    EXPECT_EQ(hipGetDeviceProperties(&props, deviceId), hipSuccess);

    return static_cast<int64_t>(GpuFpReferenceMatmul::TILE_SIZE)
           * static_cast<int64_t>(props.maxGridSize[1]);
}

} // namespace

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_MAtMaxMMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxM = getMaxMatrixMForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxM) - 1 + 1 + static_cast<size_t>(maxM) - 1) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({maxM - 1, 1});
    Tensor<float> b({1, 1});
    Tensor<float> c({maxM - 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul(a, b, c));
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_MAtMaxMSucceeds)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxM = getMaxMatrixMForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxM) + 1 + static_cast<size_t>(maxM)) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({maxM, 1});
    Tensor<float> b({1, 1});
    Tensor<float> c({maxM, 1});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul(a, b, c));
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_MAboveMaxMThrows)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxM = getMaxMatrixMForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxM) + 1 + 1 + static_cast<size_t>(maxM) + 1) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({maxM + 1, 1});
    Tensor<float> b({1, 1});
    Tensor<float> c({maxM + 1, 1});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul(a, b, c), std::runtime_error);
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_NAtMaxNMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxN = getMaxMatrixNForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxN) - 1 + 1 + static_cast<size_t>(maxN) - 1) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({1, 1});
    Tensor<float> b({1, maxN - 1});
    Tensor<float> c({1, maxN - 1});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul(a, b, c));
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_NAtMaxNSucceeds)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxN = getMaxMatrixNForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxN) + 1 + static_cast<size_t>(maxN)) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({1, 1});
    Tensor<float> b({1, maxN});
    Tensor<float> c({1, maxN});

    EXPECT_NO_THROW(GpuFpReferenceMatmul::matmul(a, b, c));
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_NAboveMaxNThrows)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    const int64_t maxN = getMaxMatrixNForCurrentDevice();

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes
        = (static_cast<size_t>(maxN) + 1 + 1 + static_cast<size_t>(maxN) + 1) // a + b + c
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({1, 1});
    Tensor<float> b({1, maxN + 1});
    Tensor<float> c({1, maxN + 1});

    EXPECT_THROW(GpuFpReferenceMatmul::matmul(a, b, c), std::runtime_error);
}

TEST(TestGpuMatmulRefEdgeCaseValidation, DISABLED_BeyondInt32MatrixIfMemoryAllows)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    constexpr int64_t M = 128;
    constexpr int64_t N = 128;
    // NOTE: K in this test should be 2^25+1, but is reduced here due to
    // slow CPU fill/reference functions. Revisit once rocRAND-based GPU fill and
    // golden references for large tensors are available.
    constexpr int64_t K = 1000000; // 128 million elements for matrix A and B

    // Calculate the required memory for a, b and c tensors
    const size_t requiredBytes = (M * K + K * N + 2 * M * N) // a + b + 2 * c (CPU + GPU)
                                 * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    Tensor<float> a({M, K});
    Tensor<float> b({K, N});
    Tensor<float> cCpu({M, N});
    Tensor<float> cGpu({M, N});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(a, -1.0f, 1.0f, seed);
    fillWithRandomValues(b, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    a.memory().hostData();
    b.memory().hostData();

    CpuFpReferenceMatmul::matmul(a, b, cCpu);
    GpuFpReferenceMatmul::matmul(a, b, cGpu);

    // Substantially raised tolerance due to the many elements that need to be multiplied and added
    assertAllClose(cCpu, cGpu, 250 * getTolerance<float>(), "C");
}
