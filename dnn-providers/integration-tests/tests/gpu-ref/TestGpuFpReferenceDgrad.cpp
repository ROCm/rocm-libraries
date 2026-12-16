// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuConvBwdRefTestFixture.hpp"

#include "ConvShapeCatalog.hpp"
#include "QuickCases.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_conv_bwd_ref_test;
using namespace gpu_conv_ref_test;

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// One-liner subclasses — each creates a distinct GTest-visible type so that
// INSTANTIATE_TEST_SUITE_P can use clean tier-only prefixes (Quick, Standard, Comprehensive, Full)
// while the suite name itself carries dimensionality and layout information.

// Default layout (NCL / NCHW / NCDHW)
class TestGpuConvBwdRef1dFp32 : public ConvBwdShapeSuite<float>
{
};
class TestGpuConvBwdRef2dFp32 : public ConvBwdShapeSuite<float>
{
};
class TestGpuConvBwdRef3dFp32 : public ConvBwdShapeSuite<float>
{
};
class TestGpuConvBwdRef1dFp16 : public ConvBwdShapeSuite<HalfType>
{
};
class TestGpuConvBwdRef2dFp16 : public ConvBwdShapeSuite<HalfType>
{
};
class TestGpuConvBwdRef3dFp16 : public ConvBwdShapeSuite<HalfType>
{
};
class TestGpuConvBwdRef1dBfp16 : public ConvBwdShapeSuite<BFloat16Type>
{
};
class TestGpuConvBwdRef2dBfp16 : public ConvBwdShapeSuite<BFloat16Type>
{
};
class TestGpuConvBwdRef3dBfp16 : public ConvBwdShapeSuite<BFloat16Type>
{
};

// Channel-last layout (NLC / NHWC / NDHWC), fp32 only. P2: kernels are stride-indexed, so
// channel-last Fp16/Bfp16 duplicate packed Fp16/Bfp16 (dtype) + channel-last Fp32 (layout).
class TestGpuConvBwdRefNlc1dFp32 : public ConvBwdShapeSuite<float>
{
};
class TestGpuConvBwdRefNhwc2dFp32 : public ConvBwdShapeSuite<float>
{
};
class TestGpuConvBwdRefNdhwc3dFp32 : public ConvBwdShapeSuite<float>
{
};

// Alias to avoid verbose braced-init-list issues inside EXPECT_THROW macros
using Vec = std::vector<int64_t>;

// ============================================================================
// TestGpuConvBwdRefValidation — validateInput throw paths (via GpuFpReferenceConvolution::dgrad)
// ============================================================================

TEST(TestGpuConvBwdRefValidation, ThrowsOnInvalidDimCount)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dx({8, 8});
    Tensor<float> w({8, 8});
    Tensor<float> dy({8, 8});

    EXPECT_THROW(GpuFpReferenceConvolution::dgrad<float>(dx, w, dy, Vec{1}, Vec{1}, Vec{0}, Vec{0}),
                 std::invalid_argument);
}

TEST(TestGpuConvBwdRefValidation, ThrowsOnWeightDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dx({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3});
    Tensor<float> dy({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::dgrad<float>(
                     dx, w, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvBwdRefValidation, ThrowsOnOutputDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dx({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::dgrad<float>(
                     dx, w, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvBwdRefValidation, ThrowsOnGroupDivisibilityAndUnsetConvMode)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dxBad({1, 4, 4, 4});
    Tensor<float> wBad({3, 2, 3, 3});
    Tensor<float> dyBad({1, 3, 2, 2});
    EXPECT_THROW(GpuFpReferenceConvolution::dgrad<float>(
                     dxBad, wBad, dyBad, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);

    Tensor<float> dx({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> dy({1, 1, 2, 2});
    EXPECT_THROW(
        GpuFpReferenceConvolution::dgrad<float>(
            dx, w, dy, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}, 1.0, 0.0, ConvMode::UNSET),
        std::invalid_argument);
}

// ============================================================================
// Standalone tests (TEST, not TEST_P)
// ============================================================================

// ============================================================================
// TestGpuConvBwdRefAsymPad — asymmetric (pre != post) padding tests
// ============================================================================

TEST(TestGpuConvBwdRefAsymPadFp32, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    // x=[1,1,3,3], w=[1,1,3,3], padding=(1,0)/(0,1) -> y=[1,1,2,2]
    runGpuVsCpuConvBwd<float>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 1e-5f);
}

TEST(TestGpuConvBwdRefAsymPadFp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvBwd<HalfType>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 5e-2f);
}

TEST(TestGpuConvBwdRefAsymPadBfp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvBwd<BFloat16Type>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 0.1f);
}

TEST(TestGpuConvBwdRefAsymPadFp32, MatchesCpuRef1dAnd3d)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvBwd<float>({2, 2, 7}, {4, 2, 3}, {2, 4, 7}, {1}, {1}, {2}, {0}, 1e-5f);
    runGpuVsCpuConvBwd<float>({1, 2, 4, 4, 4},
                              {2, 2, 3, 2, 3},
                              {1, 2, 3, 4, 4},
                              {1, 1, 1},
                              {1, 1, 1},
                              {1, 0, 2},
                              {0, 1, 0},
                              1e-5f);
}

// ============================================================================
// TestGpuConvBwdRefAlphaBeta — alpha/beta scaling tests
// ============================================================================

TEST(TestGpuConvBwdRefAlphaBeta, AlphaOnly)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dxRef({1, 1, 4, 4});
    Tensor<float> dxScaled({1, 1, 4, 4});

    const unsigned int seed = 42;
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Compute with alpha=1.0
    GpuFpReferenceConvolution::dgrad<float>(dxRef, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});

    // Compute with alpha=2.0
    GpuFpReferenceConvolution::dgrad<float>(
        dxScaled, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, 2.0);

    const auto* refData = dxRef.memory().hostData();
    const auto* scaledData = dxScaled.memory().hostData();
    const auto numElements = dxRef.elementCount();

    for(size_t i = 0; i < numElements; ++i)
    {
        ASSERT_NEAR(scaledData[i], 2.0f * refData[i], 1e-5f) << "Alpha scaling failed at " << i;
    }
}

TEST(TestGpuConvBwdRefAlphaBeta, BetaAccumulate)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dxTensor({1, 1, 4, 4});

    const unsigned int seed = 42;
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);
    dxTensor.fillWithValue(1.0f);

    // Pre-fill dx with 1.0, then compute with alpha=1.0, beta=1.0
    // Result should be dgrad(dy,w) + 1.0
    Tensor<float> dxNoAccum({1, 1, 4, 4});
    GpuFpReferenceConvolution::dgrad<float>(dxNoAccum, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::dgrad<float>(
        dxTensor, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, 1.0, 1.0);

    const auto* noAccumData = dxNoAccum.memory().hostData();
    const auto* accumData = dxTensor.memory().hostData();
    const auto numElements = dxTensor.elementCount();

    for(size_t i = 0; i < numElements; ++i)
    {
        ASSERT_NEAR(accumData[i], noAccumData[i] + 1.0f, 1e-5f)
            << "Beta accumulation failed at " << i;
    }
}

TEST(TestGpuConvBwdRefAlphaBeta, BetaZeroSkipsRead)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> dyTensor({1, 1, 2, 2});
    Tensor<float> dxBetaZero({1, 1, 4, 4});
    Tensor<float> dxDefault({1, 1, 4, 4});

    const unsigned int seed = 42;
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Pre-fill with garbage — should be ignored when beta=0
    dxBetaZero.fillWithValue(999.0f);

    GpuFpReferenceConvolution::dgrad<float>(dxDefault, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::dgrad<float>(
        dxBetaZero, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, 1.0, 0.0);

    const auto* defaultData = dxDefault.memory().hostData();
    const auto* betaZeroData = dxBetaZero.memory().hostData();
    const auto numElements = dxDefault.elementCount();

    for(size_t i = 0; i < numElements; ++i)
    {
        ASSERT_NEAR(betaZeroData[i], defaultData[i], 1e-5f)
            << "Beta=0 should ignore pre-filled data at " << i;
    }
}

// ============================================================================
// TestGpuConvBwdRefStridedFp32 — non-packed (strided) tensor tests
// ============================================================================

TEST(TestGpuConvBwdRefStridedFp32, NonPackedOutput)
{
    SKIP_IF_NO_DEVICES();

    // dx: [1, 2, 4, 4] with inter-channel gap (stride[1]=32 vs packed 16)
    const std::vector<int64_t> dxDims = {1, 2, 4, 4};
    const std::vector<int64_t> dxStrides = {64, 32, 4, 1};

    Tensor<float> dxCpu(dxDims, dxStrides);
    Tensor<float> dxGpu(dxDims, dxStrides);
    Tensor<float> wTensor({1, 2, 3, 3});
    Tensor<float> dyTensor({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::dgrad<float, float, float, double>(
        dxCpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::dgrad<float, float, float, double>(
        dxGpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(dxCpu, dxGpu, 1e-5f);
}

TEST(TestGpuConvBwdRefStridedFp32, NonPackedInput)
{
    SKIP_IF_NO_DEVICES();

    // dy: [1, 1, 4, 4] with inter-row gap (stride[2]=8 vs packed 4)
    const std::vector<int64_t> dyDims = {1, 1, 4, 4};
    const std::vector<int64_t> dyStrides = {32, 32, 8, 1};

    Tensor<float> dxCpu({1, 1, 6, 6});
    Tensor<float> dxGpu({1, 1, 6, 6});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> dyTensor(dyDims, dyStrides);

    const unsigned int seed = 42;
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::dgrad<float, float, float, double>(
        dxCpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::dgrad<float, float, float, double>(
        dxGpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(dxCpu, dxGpu, 1e-5f);
}

// ============================================================================
// TestGpuConvBwdRefMixedType — separate DX/DY type tests
// ============================================================================

TEST(TestGpuConvBwdRefMixedType, FloatDxHalfWeight)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dxCpu({1, 1, 4, 4});
    Tensor<float> dxGpu({1, 1, 4, 4});
    Tensor<HalfType> wTensor({1, 1, 3, 3});
    Tensor<float> dyTensor({1, 1, 2, 2});

    compareGpuVsCpuConvBwd<float, HalfType, float, double>(
        dxCpu, dxGpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 5e-2f, 1.0f);
}

TEST(TestGpuConvBwdRefMixedType, HalfDxFloatWeight)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> dxCpu({1, 1, 4, 4});
    Tensor<HalfType> dxGpu({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<HalfType> dyTensor({1, 1, 2, 2});

    compareGpuVsCpuConvBwd<HalfType, float, HalfType, double>(
        dxCpu, dxGpu, wTensor, dyTensor, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 5e-2f, 1.0f);
}

TEST(TestGpuConvBwdRefInt8, QuantizedAlphaBetaWithNarrowComputeToSinglePrecision)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dx({1, 1, 1, 2});
    Tensor<int8_t> w({1, 1, 1, 2});
    Tensor<uint8_t> dy({1, 1, 1, 1});
    dy.setHostValue(uint8_t{3}, 0, 0, 0, 0);
    w.setHostValue(int8_t{1}, 0, 0, 0, 0);
    w.setHostValue(int8_t{3}, 0, 0, 0, 1);
    dx.setHostValue(1.5f, 0, 0, 0, 0);
    dx.setHostValue(2.5f, 0, 0, 0, 1);

    GpuFpReferenceConvolution::dgrad<float, int8_t, uint8_t, int32_t>(
        dx, w, dy, {1, 1}, {1, 1}, {0, 0}, 0.5, 0.25, ConvMode::CONVOLUTION);

    // Flipped w = [3, 1]:
    // dx[0]: 0.5 * (3*3) + 0.25 * 1.5 = 4.5 + 0.375 = 4.875
    // dx[1]: 0.5 * (3*1) + 0.25 * 2.5 = 1.5 + 0.625 = 2.125
    const auto* dxPtr = dx.memory().hostData();
    EXPECT_NEAR(dxPtr[0], 4.875f, 1e-5f);
    EXPECT_NEAR(dxPtr[1], 2.125f, 1e-5f);
}

TEST(TestGpuConvBwdRefFp64, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvBwd<double, double>(
        {2, 4, 4, 5}, {6, 2, 3, 2}, {2, 6, 2, 4}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 1e-12f);
}

TEST(TestGpuConvBwdRefConvMode, MatchesCpuRefAllSpatialRanks)
{
    SKIP_IF_NO_DEVICES();

    const auto runCase = [](const std::vector<int64_t>& dxDims,
                            const std::vector<int64_t>& wDims,
                            const std::vector<int64_t>& dyDims,
                            const std::vector<int64_t>& strides,
                            const std::vector<int64_t>& dilations,
                            const std::vector<int64_t>& prePad,
                            const std::vector<int64_t>& postPad) {
        Tensor<float> dxCpu(dxDims);
        Tensor<float> dxGpu(dxDims);
        Tensor<float> w(wDims);
        Tensor<float> dy(dyDims);
        fillWithRandomValues(dy, -1.0f, 1.0f, 13);
        fillWithRandomValues(w, -1.0f, 1.0f, 24);
        dy.memory().hostData();
        w.memory().hostData();

        CpuFpReferenceConvolution::dgrad<float, float, float, double>(
            dxCpu, w, dy, strides, dilations, prePad, postPad, ConvMode::CONVOLUTION);
        GpuFpReferenceConvolution::dgrad<float, float, float, double>(
            dxGpu, w, dy, strides, dilations, prePad, postPad, 1.0, 0.0, ConvMode::CONVOLUTION);
        assertAllClose(dxCpu, dxGpu, 1e-5f);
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

TEST(TestGpuConvBwdRefNd, MatchesCpuRefPackedAndNonPacked)
{
    SKIP_IF_NO_DEVICES();

    for(const auto mode : {ConvMode::CROSS_CORRELATION, ConvMode::CONVOLUTION})
    {
        const std::vector<int64_t> dxDims = {2, 4, 4, 3, 4, 3};
        const std::vector<int64_t> dxStrides = {640, 160, 40, 13, 3, 1};
        const std::vector<int64_t> wDims = {6, 2, 2, 2, 3, 2};
        const std::vector<int64_t> dyDims = {2, 6, 3, 2, 3, 2};
        const std::vector<int64_t> dyStrides = {240, 38, 12, 6, 2, 1};

        Tensor<float> dxCpu(dxDims, dxStrides);
        Tensor<float> dxGpu(dxDims, dxStrides);
        Tensor<float> w(wDims);
        Tensor<float> dy(dyDims, dyStrides);
        fillWithRandomValues(dy, -1.0f, 1.0f, 51);
        fillWithRandomValues(w, -1.0f, 1.0f, 52);
        dy.memory().hostData();
        w.memory().hostData();

        CpuFpReferenceConvolution::dgrad<float, float, float, double>(
            dxCpu, w, dy, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 1, 0}, {0, 0, 0, 0}, mode);
        GpuFpReferenceConvolution::dgrad<float, float, float, double>(
            dxGpu, w, dy, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 1, 0}, {0, 0, 0, 0}, 1.0, 0.0, mode);
        assertAllClose(dxCpu, dxGpu, 1e-4f);
    }
}

// ============================================================================
// TestGpuConvBwdRefShapes — parameterized shape coverage across types
// TEST_P definitions for the fixture classes from the shared header.
// ============================================================================

// Default layout (NCL / NCHW / NCDHW)
TEST_P(TestGpuConvBwdRef1dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef2dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef3dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef1dFp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef2dFp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef3dFp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef1dBfp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef2dBfp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRef3dBfp16, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}

// Channel-last layout (NLC / NHWC / NDHWC)
TEST_P(TestGpuConvBwdRefNlc1dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRefNhwc2dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}
TEST_P(TestGpuConvBwdRefNdhwc3dFp32, MatchesCpuRef)
{
    this->runConvBwdShapeTest();
}

// ============================================================================
// Default layout (NCHW/NCDHW/NCL) instantiations.
// Quick runs one fp32 case per dimensionality in the quick tier; the fp32 small catalogs (followed
// by the medium catalogs, see below) and the fp16/bfp16 small shapes run in Standard;
// Comprehensive/Full shapes are filtered via --gtest_filter.
// ============================================================================

// fp32
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvBwdRef2dFp32,
                         ::testing::ValuesIn(quickCase(getSmall2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvBwdRef3dFp32,
                         ::testing::ValuesIn(quickCase(getSmall3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvBwdRef1dFp32,
                         ::testing::ValuesIn(quickCase(getSmall1dConvCases())),
                         byTag());

// fp16
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef2dFp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef1dFp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef3dFp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// bfp16
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef2dBfp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef1dBfp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef3dBfp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// ============================================================================
// Default layout (NCL/NCHW/NCDHW) — standard/comprehensive/full shapes.
// Standard runs the small catalog followed by the medium catalog (concatCases).
// Filter with --gtest_filter="Quick*" for quick runs.
// ============================================================================

// fp32
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef1dFp32,
                         ::testing::ValuesIn(concatCases(getSmall1dConvCases(),
                                                         getMedium1dDgradCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef2dFp32,
                         ::testing::ValuesIn(concatCases(getSmall2dConvCases(),
                                                         getMedium2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRef3dFp32,
                         ::testing::ValuesIn(concatCases(getSmall3dConvCases(),
                                                         getMedium3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRef1dFp32,
                         ::testing::ValuesIn(getLargeEdge1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRef2dFp32,
                         ::testing::ValuesIn(getLargeEdge2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRef3dFp32,
                         ::testing::ValuesIn(getLargeEdge3dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRef1dFp32,
                         ::testing::ValuesIn(getLargeStress1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRef2dFp32,
                         ::testing::ValuesIn(getLargeStress2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRef3dFp32,
                         ::testing::ValuesIn(getLargeStress3dConvCases()),
                         byTag());

// fp16/bfp16: small shapes only (Standard); no Comprehensive/Full instantiation. P1: dtype only
// affects per-element conversion; shape/grid boundaries are covered by fp32.

// ============================================================================
// Channel-last (NLC/NHWC/NDHWC) — standard/comprehensive/full shapes.
// ============================================================================

// fp32 only (P2: stride-only layout; fp16/bfp16 channel-last omitted)
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall1dConvCases(), getMedium1dDgradCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall2dConvCases(), getMedium2dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvBwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall3dConvCases(), getMedium3dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvBwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvBwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress3dConvCases())),
                         byTag());
