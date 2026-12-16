// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuConvWgradRefTestFixture.hpp"

#include "ConvShapeCatalog.hpp"
#include "QuickCases.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_conv_wgrad_ref_test;
using namespace gpu_conv_ref_test;

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// One-liner subclasses — each creates a distinct GTest-visible type so that
// INSTANTIATE_TEST_SUITE_P can use clean tier-only prefixes (Quick, Standard, Comprehensive, Full)
// while the suite name itself carries dimensionality and layout information.

// Default layout (NCL / NCHW / NCDHW)
class TestGpuConvWrwRef1dFp32 : public ConvWgradShapeSuite<float>
{
};
class TestGpuConvWrwRef2dFp32 : public ConvWgradShapeSuite<float>
{
};
class TestGpuConvWrwRef3dFp32 : public ConvWgradShapeSuite<float>
{
};
class TestGpuConvWrwRef1dFp16 : public ConvWgradShapeSuite<HalfType>
{
};
class TestGpuConvWrwRef2dFp16 : public ConvWgradShapeSuite<HalfType>
{
};
class TestGpuConvWrwRef3dFp16 : public ConvWgradShapeSuite<HalfType>
{
};
class TestGpuConvWrwRef1dBfp16 : public ConvWgradShapeSuite<BFloat16Type>
{
};
class TestGpuConvWrwRef2dBfp16 : public ConvWgradShapeSuite<BFloat16Type>
{
};
class TestGpuConvWrwRef3dBfp16 : public ConvWgradShapeSuite<BFloat16Type>
{
};

// Channel-last layout (NLC / NHWC / NDHWC), fp32 only. P2: kernels are stride-indexed, so
// channel-last Fp16/Bfp16 duplicate packed Fp16/Bfp16 (dtype) + channel-last Fp32 (layout).
class TestGpuConvWrwRefNlc1dFp32 : public ConvWgradShapeSuite<float>
{
};
class TestGpuConvWrwRefNhwc2dFp32 : public ConvWgradShapeSuite<float>
{
};
class TestGpuConvWrwRefNdhwc3dFp32 : public ConvWgradShapeSuite<float>
{
};

// Alias to avoid verbose braced-init-list issues inside EXPECT_THROW macros
using Vec = std::vector<int64_t>;

// ============================================================================
// TestGpuConvWrwRefValidation — validateInput throw paths (via wgrad)
// ============================================================================

TEST(TestGpuConvWrwRefValidation, ThrowsOnInvalidDimCount)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({8, 8});
    Tensor<float> dw({8, 8});
    Tensor<float> dy({8, 8});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(x, dw, dy, Vec{1}, Vec{1}, Vec{0}, Vec{0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnWeightDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnOutputDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnStridesSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(
        GpuFpReferenceConvolution::wgrad<float>(x, dw, dy, Vec{1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
        std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnDilationsSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnPrePaddingSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(
        GpuFpReferenceConvolution::wgrad<float>(x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0}, Vec{0, 0}),
        std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnPostPaddingSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnZeroStride)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{0, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnNegativeDilation)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, -1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnNegativePrePadding)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{-1, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnNegativePostPadding)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, -1}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnOutputDimValueMismatch)
{
    SKIP_IF_NO_DEVICES();
    // Input [1,1,4,4], kernel [1,1,3,3], no padding, stride 1 -> expected dy [1,1,2,2]
    // Provide wrong dy dims [1,1,3,3]
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 3, 3});

    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvWrwRefValidation, ThrowsOnGroupDivisibilityAndUnsetConvMode)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> xBad({1, 4, 4, 4});
    Tensor<float> dwBad({3, 2, 3, 3});
    Tensor<float> dyBad({1, 3, 2, 2});
    EXPECT_THROW(GpuFpReferenceConvolution::wgrad<float>(
                     xBad, dwBad, dyBad, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);

    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> dw({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});
    EXPECT_THROW(
        GpuFpReferenceConvolution::wgrad<float>(
            x, dw, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}, 1.0, 0.0, ConvMode::UNSET),
        std::invalid_argument);
}

// ============================================================================
// TestGpuConvWrwRefAsymPad — asymmetric (pre != post) padding tests
// ============================================================================

TEST(TestGpuConvWrwRefAsymPadFp32, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvWrw<float>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 1e-5f);
}

TEST(TestGpuConvWrwRefAsymPadFp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvWrw<HalfType>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 5e-2f);
}

TEST(TestGpuConvWrwRefAsymPadBfp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvWrw<BFloat16Type>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 0.1f);
}

TEST(TestGpuConvWrwRefAsymPadFp32, MatchesCpuRef1dAnd3d)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvWrw<float>({2, 2, 7}, {4, 2, 3}, {2, 4, 7}, {1}, {1}, {2}, {0}, 1e-5f);
    runGpuVsCpuConvWrw<float>({1, 2, 4, 4, 4},
                              {2, 2, 3, 2, 3},
                              {1, 2, 3, 4, 4},
                              {1, 1, 1},
                              {1, 1, 1},
                              {1, 0, 2},
                              {0, 1, 0},
                              1e-5f);
}

// ============================================================================
// TestGpuConvWrwRefAlphaBeta — alpha/beta scaling tests
// ============================================================================

TEST(TestGpuConvWrwRefAlphaBeta, AlphaOnly)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dwRef({1, 1, 3, 3});
    Tensor<float> dwScaled({1, 1, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Compute with alpha=1.0
    GpuFpReferenceConvolution::wgrad<float>(xTensor, dwRef, dyTensor, {1, 1}, {1, 1}, {0, 0});

    // Compute with alpha=2.0
    GpuFpReferenceConvolution::wgrad<float>(
        xTensor, dwScaled, dyTensor, {1, 1}, {1, 1}, {0, 0}, 2.0);

    const auto* refData = dwRef.memory().hostData();
    const auto* scaledData = dwScaled.memory().hostData();

    for(size_t i = 0; i < 9; ++i)
    {
        ASSERT_NEAR(scaledData[i], 2.0f * refData[i], 1e-5f) << "Alpha scaling failed at " << i;
    }
}

TEST(TestGpuConvWrwRefAlphaBeta, BetaAccumulate)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dwTensor({1, 1, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);
    dwTensor.fillWithValue(1.0f);

    // Pre-fill dw with 1.0, then compute with alpha=1.0, beta=1.0
    // Result should be wgrad(x, dy) + 1.0
    Tensor<float> dwNoAccum({1, 1, 3, 3});
    GpuFpReferenceConvolution::wgrad<float>(xTensor, dwNoAccum, dyTensor, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::wgrad<float>(
        xTensor, dwTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, 1.0, 1.0);

    const auto* noAccumData = dwNoAccum.memory().hostData();
    const auto* accumData = dwTensor.memory().hostData();

    for(size_t i = 0; i < 9; ++i)
    {
        ASSERT_NEAR(accumData[i], noAccumData[i] + 1.0f, 1e-5f)
            << "Beta accumulation failed at " << i;
    }
}

TEST(TestGpuConvWrwRefAlphaBeta, BetaZeroSkipsRead)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dwBetaZero({1, 1, 3, 3});
    Tensor<float> dwDefault({1, 1, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Pre-fill with garbage — should be ignored when beta=0
    dwBetaZero.fillWithValue(999.0f);

    GpuFpReferenceConvolution::wgrad<float>(xTensor, dwDefault, dyTensor, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::wgrad<float>(
        xTensor, dwBetaZero, dyTensor, {1, 1}, {1, 1}, {0, 0}, 1.0, 0.0);

    const auto* defaultData = dwDefault.memory().hostData();
    const auto* betaZeroData = dwBetaZero.memory().hostData();

    for(size_t i = 0; i < 9; ++i)
    {
        ASSERT_NEAR(betaZeroData[i], defaultData[i], 1e-5f)
            << "Beta=0 should ignore pre-filled data at " << i;
    }
}

// ============================================================================
// TestGpuConvWrwRefStridedFp32 — non-packed (strided) tensor tests
// ============================================================================

TEST(TestGpuConvWrwRefStridedFp32, NonPackedInput)
{
    SKIP_IF_NO_DEVICES();

    // x: [1, 2, 4, 4] with inter-channel gap (stride[1]=32 vs packed 16)
    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {64, 32, 4, 1}; // packed would be {32, 16, 4, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dwCpu({1, 2, 3, 3});
    Tensor<float> dwGpu({1, 2, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwCpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwGpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(dwCpu, dwGpu, 1e-5f);
}

TEST(TestGpuConvWrwRefStridedFp32, NonPackedDy)
{
    SKIP_IF_NO_DEVICES();

    // dy: [1, 1, 4, 4] with inter-row gap (stride[2]=8 vs packed 4)
    const std::vector<int64_t> dyDims = {1, 1, 4, 4};
    const std::vector<int64_t> dyStrides = {32, 32, 8, 1}; // packed would be {16, 16, 4, 1}

    Tensor<float> xTensor({1, 1, 6, 6});
    Tensor<float> dyTensor(dyDims, dyStrides);
    Tensor<float> dwCpu({1, 1, 3, 3});
    Tensor<float> dwGpu({1, 1, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwCpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwGpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(dwCpu, dwGpu, 1e-5f);
}

TEST(TestGpuConvWrwRefStridedFp32, NonPackedInputAndDy)
{
    SKIP_IF_NO_DEVICES();

    // Both x and dy have non-packed strides with inter-row gaps
    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {64, 32, 6, 1}; // packed would be {32, 16, 4, 1}

    const std::vector<int64_t> dyDims = {1, 1, 2, 2};
    const std::vector<int64_t> dyStrides = {8, 8, 4, 1}; // packed would be {4, 4, 2, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> dyTensor(dyDims, dyStrides);
    Tensor<float> dwCpu({1, 2, 3, 3});
    Tensor<float> dwGpu({1, 2, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwCpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwGpu, dyTensor, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(dwCpu, dwGpu, 1e-5f);
}

TEST(TestGpuConvWrwRefStridedFp32, NonPackedWithPadding)
{
    SKIP_IF_NO_DEVICES();

    // Non-packed input with padding to exercise both features together
    const std::vector<int64_t> xDims = {1, 2, 3, 3};
    const std::vector<int64_t> xStrides = {36, 18, 3, 1}; // packed would be {18, 9, 3, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> dyTensor({1, 1, 3, 3});
    Tensor<float> dwCpu({1, 2, 3, 3});
    Tensor<float> dwGpu({1, 2, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwCpu, dyTensor, {1, 1}, {1, 1}, {1, 1});

    GpuFpReferenceConvolution::wgrad<float, float, float, double>(
        xTensor, dwGpu, dyTensor, {1, 1}, {1, 1}, {1, 1});

    assertAllClose(dwCpu, dwGpu, 1e-5f);
}

TEST(TestGpuConvWrwRefInt8, QuantizedAlphaBetaWithNarrowComputeToSinglePrecision)
{
    SKIP_IF_NO_DEVICES();

    Tensor<uint8_t> x({1, 1, 1, 3});
    Tensor<float> dw({1, 1, 1, 2});
    Tensor<int8_t> dy({1, 1, 1, 2});
    x.setHostValue(uint8_t{1}, 0, 0, 0, 0);
    x.setHostValue(uint8_t{2}, 0, 0, 0, 1);
    x.setHostValue(uint8_t{3}, 0, 0, 0, 2);
    dy.setHostValue(int8_t{1}, 0, 0, 0, 0);
    dy.setHostValue(int8_t{2}, 0, 0, 0, 1);
    dw.setHostValue(1.5f, 0, 0, 0, 0);
    dw.setHostValue(2.5f, 0, 0, 0, 1);

    GpuFpReferenceConvolution::wgrad<uint8_t, float, int8_t, int32_t>(
        x, dw, dy, {1, 1}, {1, 1}, {0, 0}, 0.5, 0.25, ConvMode::CONVOLUTION);

    // ConvMode::CONVOLUTION:
    // acc[0] = x[1]*dy[0] + x[2]*dy[1] = 2*1 + 3*2 = 8 -> 0.5*8 + 0.25*1.5 = 4.375
    // acc[1] = x[0]*dy[0] + x[1]*dy[1] = 1*1 + 2*2 = 5 -> 0.5*5 + 0.25*2.5 = 3.125
    const auto* dwPtr = dw.memory().hostData();
    EXPECT_NEAR(dwPtr[0], 4.375f, 1e-5f);
    EXPECT_NEAR(dwPtr[1], 3.125f, 1e-5f);
}

TEST(TestGpuConvWrwRefFp64, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvWrw<double, double>(
        {2, 4, 4, 5}, {6, 2, 3, 2}, {2, 6, 2, 4}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 1e-12f);
}

TEST(TestGpuConvWrwRefConvMode, MatchesCpuRefAllSpatialRanks)
{
    SKIP_IF_NO_DEVICES();

    const auto runCase = [](const std::vector<int64_t>& xDims,
                            const std::vector<int64_t>& wDims,
                            const std::vector<int64_t>& dyDims,
                            const std::vector<int64_t>& strides,
                            const std::vector<int64_t>& dilations,
                            const std::vector<int64_t>& prePad,
                            const std::vector<int64_t>& postPad) {
        Tensor<float> x(xDims);
        Tensor<float> dy(dyDims);
        Tensor<float> dwCpu(wDims);
        Tensor<float> dwGpu(wDims);
        fillWithRandomValues(x, -1.0f, 1.0f, 15);
        fillWithRandomValues(dy, -1.0f, 1.0f, 26);
        x.memory().hostData();
        dy.memory().hostData();

        CpuFpReferenceConvolution::wgrad<float, float, float, double>(
            x, dwCpu, dy, strides, dilations, prePad, postPad, ConvMode::CONVOLUTION);
        GpuFpReferenceConvolution::wgrad<float, float, float, double>(
            x, dwGpu, dy, strides, dilations, prePad, postPad, 1.0, 0.0, ConvMode::CONVOLUTION);
        assertAllClose(dwCpu, dwGpu, 1e-5f);
    };

    runCase({2, 4, 9}, {6, 2, 3}, {2, 6, 4}, {2}, {2}, {1}, {2});
    runCase({2, 4, 6, 7}, {6, 2, 3, 2}, {2, 6, 3, 6}, {2, 1}, {1, 2}, {1, 0}, {0, 1});
    runCase({1, 2, 5, 5, 6},
            {4, 2, 2, 3, 2},
            {1, 4, 3, 3, 4},
            {2, 1, 2},
            {1, 2, 1},
            {1, 1, 0},
            {0, 1, 2});
}

TEST(TestGpuConvWrwRefNd, MatchesCpuRefPackedAndNonPacked)
{
    SKIP_IF_NO_DEVICES();

    for(const auto mode : {ConvMode::CROSS_CORRELATION, ConvMode::CONVOLUTION})
    {
        const std::vector<int64_t> xDims = {2, 4, 4, 3, 4, 3};
        const std::vector<int64_t> xStrides = {640, 160, 40, 13, 3, 1};
        const std::vector<int64_t> dwDims = {6, 2, 2, 2, 3, 2};
        const std::vector<int64_t> dyDims = {2, 6, 3, 2, 3, 2};
        const std::vector<int64_t> dyStrides = {240, 38, 12, 6, 2, 1};

        Tensor<float> x(xDims, xStrides);
        Tensor<float> dy(dyDims, dyStrides);
        Tensor<float> dwCpu(dwDims);
        Tensor<float> dwGpu(dwDims);
        fillWithRandomValues(x, -1.0f, 1.0f, 61);
        fillWithRandomValues(dy, -1.0f, 1.0f, 62);
        x.memory().hostData();
        dy.memory().hostData();

        CpuFpReferenceConvolution::wgrad<float, float, float, double>(
            x, dwCpu, dy, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 1, 0}, {0, 0, 0, 0}, mode);
        GpuFpReferenceConvolution::wgrad<float, float, float, double>(
            x, dwGpu, dy, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 1, 0}, {0, 0, 0, 0}, 1.0, 0.0, mode);
        assertAllClose(dwCpu, dwGpu, 1e-4f);
    }
}

// ============================================================================
// TestGpuConvWrwRefShapes — parameterized shape coverage across types
// TEST_P definitions for the fixture classes from the shared header.
// ============================================================================

// Default layout (NCL / NCHW / NCDHW)
TEST_P(TestGpuConvWrwRef1dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef2dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef3dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef1dFp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef2dFp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef3dFp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef1dBfp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef2dBfp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRef3dBfp16, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}

// Channel-last layout (NLC / NHWC / NDHWC)
TEST_P(TestGpuConvWrwRefNlc1dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRefNhwc2dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}
TEST_P(TestGpuConvWrwRefNdhwc3dFp32, MatchesCpuRef)
{
    this->runConvWgradShapeTest();
}

// ============================================================================
// Default layout (NCHW/NCDHW/NCL) instantiations.
// Quick runs one fp32 case per dimensionality in the quick tier; the fp32 small catalogs (followed
// by the medium catalogs, see below) and the fp16/bfp16 small shapes run in Standard;
// Comprehensive/Full shapes are filtered via --gtest_filter.
// ============================================================================

// fp32 NCHW/NCDHW
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvWrwRef2dFp32,
                         ::testing::ValuesIn(quickCase(getSmall2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvWrwRef3dFp32,
                         ::testing::ValuesIn(quickCase(getSmall3dConvCases())),
                         byTag());

// fp32 NCL: 1D shapes
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvWrwRef1dFp32,
                         ::testing::ValuesIn(quickCase(getSmall1dConvCases())),
                         byTag());

// fp16 NCHW/NCDHW/NCL
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef2dFp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef1dFp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef3dFp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// bfp16 NCHW/NCDHW/NCL
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef2dBfp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef1dBfp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef3dBfp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// ============================================================================
// Default layout (NCL/NCHW/NCDHW) — standard/comprehensive/full shapes.
// Standard runs the small catalog followed by the medium catalog (concatCases).
// Filter with --gtest_filter="Quick*" for quick runs.
// ============================================================================

// fp32
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef1dFp32,
                         ::testing::ValuesIn(concatCases(getSmall1dConvCases(),
                                                         getMedium1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef2dFp32,
                         ::testing::ValuesIn(concatCases(getSmall2dConvCases(),
                                                         getMedium2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRef3dFp32,
                         ::testing::ValuesIn(concatCases(getSmall3dConvCases(),
                                                         getMedium3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRef1dFp32,
                         ::testing::ValuesIn(getLargeEdge1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRef2dFp32,
                         ::testing::ValuesIn(getLargeEdge2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRef3dFp32,
                         ::testing::ValuesIn(getLargeEdge3dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRef1dFp32,
                         ::testing::ValuesIn(getLargeStress1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRef2dFp32,
                         ::testing::ValuesIn(getLargeStress2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRef3dFp32,
                         ::testing::ValuesIn(getLargeStress3dConvCases()),
                         byTag());

// fp16/bfp16: small shapes only (Standard); no Comprehensive/Full instantiation. P1: dtype only
// affects per-element conversion; shape/grid boundaries are covered by fp32.

// ============================================================================
// Channel-last (NLC/NHWC/NDHWC) — standard/comprehensive/full shapes.
// ============================================================================

// fp32 only (P2: stride-only layout; fp16/bfp16 channel-last omitted)
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall1dConvCases(), getMedium1dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall2dConvCases(), getMedium2dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvWrwRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall3dConvCases(), getMedium3dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvWrwRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvWrwRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress3dConvCases())),
                         byTag());
