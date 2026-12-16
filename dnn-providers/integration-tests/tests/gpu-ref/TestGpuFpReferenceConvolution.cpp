// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuConvFwdRefTestFixture.hpp"

#include "ConvShapeCatalog.hpp"
#include "QuickCases.hpp"

#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/ConvolutionValidation.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gpu_conv_fwd_ref_test;
using namespace gpu_conv_ref_test;

using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// One-liner subclasses — each creates a distinct GTest-visible type so that
// INSTANTIATE_TEST_SUITE_P can use clean tier-only prefixes (Quick, Standard, Comprehensive, Full)
// while the suite name itself carries dimensionality and layout information.

// Default layout (NCL / NCHW / NCDHW)
class TestGpuConvFwdRef1dFp32 : public ConvFwdShapeSuite<float>
{
};
class TestGpuConvFwdRef2dFp32 : public ConvFwdShapeSuite<float>
{
};
class TestGpuConvFwdRef3dFp32 : public ConvFwdShapeSuite<float>
{
};
class TestGpuConvFwdRef1dFp16 : public ConvFwdShapeSuite<HalfType>
{
};
class TestGpuConvFwdRef2dFp16 : public ConvFwdShapeSuite<HalfType>
{
};
class TestGpuConvFwdRef3dFp16 : public ConvFwdShapeSuite<HalfType>
{
};
class TestGpuConvFwdRef1dBfp16 : public ConvFwdShapeSuite<BFloat16Type>
{
};
class TestGpuConvFwdRef2dBfp16 : public ConvFwdShapeSuite<BFloat16Type>
{
};
class TestGpuConvFwdRef3dBfp16 : public ConvFwdShapeSuite<BFloat16Type>
{
};

// Channel-last layout (NLC / NHWC / NDHWC), fp32 only. P2: kernels are stride-indexed, so
// channel-last Fp16/Bfp16 duplicate packed Fp16/Bfp16 (dtype) + channel-last Fp32 (layout).
class TestGpuConvFwdRefNlc1dFp32 : public ConvFwdShapeSuite<float>
{
};
class TestGpuConvFwdRefNhwc2dFp32 : public ConvFwdShapeSuite<float>
{
};
class TestGpuConvFwdRefNdhwc3dFp32 : public ConvFwdShapeSuite<float>
{
};

// Alias to avoid verbose braced-init-list issues inside EXPECT_THROW macros
using Vec = std::vector<int64_t>;

// ============================================================================
// TestConvolutionValidation — input validation error paths (CPU-only).
// The parameterized shape tests (INSTANTIATE_TEST_SUITE_P) only run valid
// configurations. These verify that invalid inputs (mismatched dims, zero
// stride, negative dilation/padding) are properly rejected with exceptions.
// ============================================================================

TEST(TestConvolutionValidation, AcceptsValidParams)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_NO_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
        x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}));
}

TEST(TestConvolutionValidation, ThrowsOnWeightDimMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnOutputDimMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnStridesSizeMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnDilationsSizeMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnPrePaddingSizeMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnPostPaddingSizeMismatch)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnZeroStride)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{0, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnNegativeDilation)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, -1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnNegativePrePadding)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{-1, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnNegativePostPadding)
{
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, -1}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnOutputDimValueMismatch)
{
    // Input [1,1,4,4], kernel [1,1,3,3], no padding, stride 1 -> expected output [1,1,2,2]
    // Provide wrong output dims [1,1,3,3]
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({1, 1, 3, 3});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnBatchMismatch)
{
    // wgrad walks the batch of y and reads x at the same batch index.
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({1, 1, 3, 3});
    const Tensor<float> y({2, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestConvolutionValidation, ThrowsOnOutputChannelMismatch)
{
    // fprop writes one y channel per weight output channel.
    const Tensor<float> x({1, 1, 4, 4});
    const Tensor<float> w({2, 1, 3, 3});
    const Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(hipdnn_test_sdk::utilities::validateConvolutionParams(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

// ============================================================================
// TestGpuConvFwdRefValidation — same validation error paths as above, but
// exercised through the GPU code path (GpuFpReferenceConvolution::fprop).
// Verifies that the GPU entry point rejects invalid inputs before launching
// any kernels.
// ============================================================================

TEST(TestGpuConvFwdRefValidation, ThrowsOnInvalidDimCount)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({8, 8});
    Tensor<float> w({8, 8});
    Tensor<float> y({8, 8});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(x, w, y, Vec{1}, Vec{1}, Vec{0}, Vec{0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnWeightDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnOutputDimMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnStridesSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(
        GpuFpReferenceConvolution::fprop<float>(x, w, y, Vec{1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
        std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnDilationsSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnPrePaddingSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(
        GpuFpReferenceConvolution::fprop<float>(x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0}, Vec{0, 0}),
        std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnPostPaddingSizeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnZeroStride)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{0, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnNegativeDilation)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, -1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnNegativePrePadding)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{-1, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnNegativePostPadding)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, -1}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnOutputDimValueMismatch)
{
    SKIP_IF_NO_DEVICES();
    // Input [1,1,4,4], kernel [1,1,3,3], no padding, stride 1 -> expected output [1,1,2,2]
    // Provide wrong output dims [1,1,3,3]
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 3, 3});

    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnZeroDimAndGroupDivisibility)
{
    SKIP_IF_NO_DEVICES();
    EXPECT_THROW(GpuFpReferenceConvolution::fprop(DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  DataType::FLOAT,
                                                  nullptr,
                                                  nullptr,
                                                  nullptr,
                                                  Vec{1, 1, 0, 4},
                                                  Vec{1, 1, 3, 3},
                                                  Vec{1, 1, 0, 2},
                                                  Vec{0, 0, 4, 1},
                                                  Vec{9, 9, 3, 1},
                                                  Vec{0, 0, 2, 1},
                                                  Vec{1, 1},
                                                  Vec{1, 1},
                                                  Vec{0, 0},
                                                  Vec{0, 0}),
                 std::invalid_argument);

    Tensor<float> xBadGroup({1, 4, 4, 4});
    Tensor<float> wBadGroup({3, 2, 3, 3});
    Tensor<float> yBadGroup({1, 3, 2, 2});
    EXPECT_THROW(GpuFpReferenceConvolution::fprop<float>(
                     xBadGroup, wBadGroup, yBadGroup, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}),
                 std::invalid_argument);
}

TEST(TestGpuConvFwdRefValidation, ThrowsOnUnsetConvMode)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> w({1, 1, 3, 3});
    Tensor<float> y({1, 1, 2, 2});
    EXPECT_THROW(
        GpuFpReferenceConvolution::fprop<float>(
            x, w, y, Vec{1, 1}, Vec{1, 1}, Vec{0, 0}, Vec{0, 0}, 1.0, 0.0, false, ConvMode::UNSET),
        std::invalid_argument);
}

// ============================================================================
// Standalone tests (TEST, not TEST_P).
// These cover execution features that the parameterized shape tests do not
// vary: asymmetric padding, alpha/beta scaling, non-packed strides, int8
// types, TF32 mode, and mixed input/weight precision.
// ============================================================================

// ============================================================================
// TestGpuConvFwdRefAsymPad — asymmetric padding (pre_pad != post_pad).
// Shape tests use symmetric padding only; these verify the kernel handles
// different pad_before vs pad_after values correctly.
// ============================================================================

TEST(TestGpuConvFwdRefAsymPadFp32, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvFwd<float>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 1e-5f);
}

TEST(TestGpuConvFwdRefAsymPadFp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvFwd<HalfType>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 5e-2f);
}

TEST(TestGpuConvFwdRefAsymPadBfp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvFwd<BFloat16Type>(
        {1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 2, 2}, {1, 1}, {1, 1}, {1, 0}, {0, 1}, 0.1f);
}

TEST(TestGpuConvFwdRefAsymPadFp32, MatchesCpuRef1dAnd3d)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvFwd<float>({2, 2, 7}, {4, 2, 3}, {2, 4, 7}, {1}, {1}, {2}, {0}, 1e-5f);
    runGpuVsCpuConvFwd<float>({1, 2, 4, 4, 4},
                              {2, 2, 3, 2, 3},
                              {1, 2, 3, 4, 4},
                              {1, 1, 1},
                              {1, 1, 1},
                              {1, 0, 2},
                              {0, 1, 0},
                              1e-5f);
}

// ============================================================================
// TestGpuConvFwdRefAlphaBeta — alpha/beta scaling.
// Shape tests always use alpha=1, beta=0. These verify that non-default
// scaling (alpha!=1, beta!=0 accumulation) works correctly.
// ============================================================================

TEST(TestGpuConvFwdRefAlphaBeta, AlphaOnly)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> yRef({1, 1, 2, 2});
    Tensor<float> yScaled({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Compute with alpha=1.0
    GpuFpReferenceConvolution::fprop<float>(xTensor, wTensor, yRef, {1, 1}, {1, 1}, {0, 0});

    // Compute with alpha=2.0
    GpuFpReferenceConvolution::fprop<float>(xTensor, wTensor, yScaled, {1, 1}, {1, 1}, {0, 0}, 2.0);

    const auto* refData = yRef.memory().hostData();
    const auto* scaledData = yScaled.memory().hostData();

    for(size_t i = 0; i < 4; ++i)
    {
        ASSERT_NEAR(scaledData[i], 2.0f * refData[i], 1e-5f) << "Alpha scaling failed at " << i;
    }
}

TEST(TestGpuConvFwdRefAlphaBeta, BetaAccumulate)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> yTensor({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);
    yTensor.fillWithValue(1.0f);

    // Pre-fill y with 1.0, then compute with alpha=1.0, beta=1.0
    // Result should be conv(x,w) + 1.0
    Tensor<float> yNoAccum({1, 1, 2, 2});
    GpuFpReferenceConvolution::fprop<float>(xTensor, wTensor, yNoAccum, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::fprop<float>(
        xTensor, wTensor, yTensor, {1, 1}, {1, 1}, {0, 0}, 1.0, 1.0);

    const auto* noAccumData = yNoAccum.memory().hostData();
    const auto* accumData = yTensor.memory().hostData();

    for(size_t i = 0; i < 4; ++i)
    {
        ASSERT_NEAR(accumData[i], noAccumData[i] + 1.0f, 1e-5f)
            << "Beta accumulation failed at " << i;
    }
}

TEST(TestGpuConvFwdRefAlphaBeta, BetaZeroSkipsRead)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> yBetaZero({1, 1, 2, 2});
    Tensor<float> yDefault({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Pre-fill with garbage — should be ignored when beta=0
    yBetaZero.fillWithValue(999.0f);

    GpuFpReferenceConvolution::fprop<float>(xTensor, wTensor, yDefault, {1, 1}, {1, 1}, {0, 0});
    GpuFpReferenceConvolution::fprop<float>(
        xTensor, wTensor, yBetaZero, {1, 1}, {1, 1}, {0, 0}, 1.0, 0.0);

    const auto* defaultData = yDefault.memory().hostData();
    const auto* betaZeroData = yBetaZero.memory().hostData();

    for(size_t i = 0; i < 4; ++i)
    {
        ASSERT_NEAR(betaZeroData[i], defaultData[i], 1e-5f)
            << "Beta=0 should ignore pre-filled data at " << i;
    }
}

// ============================================================================
// TestGpuConvFwdRefStridedFp32 — non-packed (strided) tensor memory layout.
// Shape tests use packed (contiguous) tensors. These verify that the kernel
// correctly handles memory gaps between elements (e.g., inter-channel or
// inter-row stride larger than the packed stride).
// ============================================================================

TEST(TestGpuConvFwdRefStridedFp32, NonPackedInput)
{
    SKIP_IF_NO_DEVICES();

    // x: [1, 2, 4, 4] with inter-channel gap (stride[1]=32 vs packed 16)
    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {64, 32, 4, 1}; // packed would be {32, 16, 4, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> wTensor({1, 2, 3, 3});
    Tensor<float> yCpu({1, 1, 2, 2});
    Tensor<float> yGpu({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yCpu, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(yCpu, yGpu, 1e-5f);
}

TEST(TestGpuConvFwdRefStridedFp32, NonPackedOutput)
{
    SKIP_IF_NO_DEVICES();

    // y: [1, 1, 4, 4] with inter-row gap (stride[2]=8 vs packed 4)
    const std::vector<int64_t> yDims = {1, 1, 4, 4};
    const std::vector<int64_t> yStrides = {32, 32, 8, 1}; // packed would be {16, 16, 4, 1}

    Tensor<float> xTensor({1, 1, 6, 6});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> yCpu(yDims, yStrides);
    Tensor<float> yGpu(yDims, yStrides);

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yCpu, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(yCpu, yGpu, 1e-5f);
}

TEST(TestGpuConvFwdRefStridedFp32, NonPackedInputAndOutput)
{
    SKIP_IF_NO_DEVICES();

    // Both x and y have non-packed strides with inter-row gaps
    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {64, 32, 6, 1}; // packed would be {32, 16, 4, 1}

    const std::vector<int64_t> yDims = {1, 1, 2, 2};
    const std::vector<int64_t> yStrides = {8, 8, 4, 1}; // packed would be {4, 4, 2, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> wTensor({1, 2, 3, 3});
    Tensor<float> yCpu(yDims, yStrides);
    Tensor<float> yGpu(yDims, yStrides);

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yCpu, {1, 1}, {1, 1}, {0, 0});

    GpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0});

    assertAllClose(yCpu, yGpu, 1e-5f);
}

TEST(TestGpuConvFwdRefStridedFp32, NonPackedWithPadding)
{
    SKIP_IF_NO_DEVICES();

    // Non-packed input with padding to exercise both features together
    const std::vector<int64_t> xDims = {1, 2, 3, 3};
    const std::vector<int64_t> xStrides = {36, 18, 3, 1}; // packed would be {18, 9, 3, 1}

    Tensor<float> xTensor(xDims, xStrides);
    Tensor<float> wTensor({1, 2, 3, 3});
    Tensor<float> yCpu({1, 1, 3, 3});
    Tensor<float> yGpu({1, 1, 3, 3});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yCpu, {1, 1}, {1, 1}, {1, 1});

    GpuFpReferenceConvolution::fprop<float, float, float, double>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {1, 1});

    assertAllClose(yCpu, yGpu, 1e-5f);
}

// ============================================================================
// TestGpuConvFwdRefInt8 — int8 input with int32 or float output.
// Shape tests only cover fp32/fp16/bfp16. These verify integer quantized
// convolution paths (int8→int32 and int8→float).
// ============================================================================

TEST(TestGpuConvFwdRefInt8, Int8ToInt32)
{
    SKIP_IF_NO_DEVICES();

    Tensor<int8_t> xTensor({1, 1, 4, 4});
    Tensor<int8_t> wTensor({1, 1, 3, 3});
    Tensor<int32_t> yGpu({1, 1, 2, 2});

    // Fill with small values that won't overflow
    const unsigned int seed = 42;
    xTensor.fillWithRandomValues(static_cast<int8_t>(-3), static_cast<int8_t>(3), seed);
    wTensor.fillWithRandomValues(static_cast<int8_t>(-2), static_cast<int8_t>(2), seed + 1);

    GpuFpReferenceConvolution::fprop<int8_t, int8_t, int32_t, int32_t>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0});

    // Verify manually: compute expected output
    const auto* x = xTensor.memory().hostData();
    const auto* w = wTensor.memory().hostData();
    const auto* y = yGpu.memory().hostData();

    // Each output element should be the sum of element-wise products of a 3x3 patch
    for(int ho = 0; ho < 2; ++ho)
    {
        for(int wo = 0; wo < 2; ++wo)
        {
            int32_t expected = 0;
            for(int kh = 0; kh < 3; ++kh)
            {
                for(int kw = 0; kw < 3; ++kw)
                {
                    expected += static_cast<int32_t>(x[(ho + kh) * 4 + (wo + kw)])
                                * static_cast<int32_t>(w[kh * 3 + kw]);
                }
            }
            ASSERT_EQ(y[ho * 2 + wo], expected)
                << "Int8->Int32 mismatch at (" << ho << "," << wo << ")";
        }
    }
}

TEST(TestGpuConvFwdRefInt8, Int8ToFloat)
{
    SKIP_IF_NO_DEVICES();

    Tensor<int8_t> xTensor({1, 1, 4, 4});
    Tensor<int8_t> wTensor({1, 1, 3, 3});
    Tensor<float> yGpu({1, 1, 2, 2});

    const unsigned int seed = 42;
    xTensor.fillWithRandomValues(static_cast<int8_t>(-3), static_cast<int8_t>(3), seed);
    wTensor.fillWithRandomValues(static_cast<int8_t>(-2), static_cast<int8_t>(2), seed + 1);

    GpuFpReferenceConvolution::fprop<int8_t, int8_t, float, float>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0});

    const auto* x = xTensor.memory().hostData();
    const auto* w = wTensor.memory().hostData();
    const auto* y = yGpu.memory().hostData();

    for(int ho = 0; ho < 2; ++ho)
    {
        for(int wo = 0; wo < 2; ++wo)
        {
            float expected = 0.0f;
            for(int kh = 0; kh < 3; ++kh)
            {
                for(int kw = 0; kw < 3; ++kw)
                {
                    expected += static_cast<float>(x[(ho + kh) * 4 + (wo + kw)])
                                * static_cast<float>(w[kh * 3 + kw]);
                }
            }
            ASSERT_NEAR(y[ho * 2 + wo], expected, 1e-5f)
                << "Int8->Float mismatch at (" << ho << "," << wo << ")";
        }
    }
}

TEST(TestGpuConvFwdRefInt8, GridStrideExceedsMaxBlocksMatchesCpu1d)
{
    SKIP_IF_NO_DEVICES();

    // 65537 * 257 = 16,843,009 > 65535 * 256 (16,776,960) elements
    constexpr int64_t N = 65537;
    constexpr int64_t WI = 257;
    constexpr int64_t TOTAL_ELEMENTS = N * WI;

    Tensor<int8_t> x({N, 1, WI});
    Tensor<int8_t> w({1, 1, 1});
    Tensor<int8_t> yCpu({N, 1, WI});
    Tensor<int8_t> yGpu({N, 1, WI});

    auto* xHost = x.memory().hostData();
    for(int64_t i = 0; i < TOTAL_ELEMENTS; ++i)
    {
        xHost[i] = static_cast<int8_t>((i % 7) - 3);
    }
    x.memory().markHostModified();
    w.memory().hostData()[0] = 2;
    w.memory().markHostModified();

    CpuFpReferenceConvolution::fprop<int8_t, int8_t, int8_t, int32_t>(x, w, yCpu, {1}, {1}, {0});
    GpuFpReferenceConvolution::fprop<int8_t, int8_t, int8_t, int32_t>(x, w, yGpu, {1}, {1}, {0});

    const GpuIntReferenceValidation<int8_t> validator;
    EXPECT_TRUE(validator.allClose(yCpu, yGpu));

    const auto* yGpuHost = yGpu.memory().hostData();
    for(const int64_t tailIdx : {int64_t{16776960}, int64_t{16777216}, TOTAL_ELEMENTS - 1})
    {
        EXPECT_EQ(yGpuHost[tailIdx], static_cast<int8_t>(2 * xHost[tailIdx]))
            << "Mismatch at tail element " << tailIdx;
    }
}

TEST(TestGpuConvFwdRefInt8, QuantizedAlphaBetaWithNarrowComputeToSinglePrecision)
{
    SKIP_IF_NO_DEVICES();

    // Verify INT32 compute + FLOAT output does NOT truncate alpha*acc or beta*y through int!
    Tensor<uint8_t> x({1, 1, 2, 2});
    Tensor<int8_t> w({1, 1, 2, 2});
    Tensor<float> y({1, 1, 1, 1});
    x.setHostValue(uint8_t{1}, 0, 0, 0, 0);
    x.setHostValue(uint8_t{2}, 0, 0, 0, 1);
    x.setHostValue(uint8_t{3}, 0, 0, 1, 0);
    x.setHostValue(uint8_t{1}, 0, 0, 1, 1);
    w.fillWithValue(int8_t{1});
    // acc = 1 + 2 + 3 + 1 = 7
    y.setHostValue(1.5f, 0, 0, 0, 0);

    GpuFpReferenceConvolution::fprop<uint8_t, int8_t, float, int32_t>(
        x, w, y, {1, 1}, {1, 1}, {0, 0}, 0.5, 0.25);

    // 0.5 * 7 + 0.25 * 1.5 = 3.5 + 0.375 = 3.875
    EXPECT_NEAR(y.memory().hostData()[0], 3.875f, 1e-5f);
}

TEST(TestGpuConvFwdRefFp64, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    runGpuVsCpuConvFwd<double, double>(
        {2, 4, 4, 5}, {6, 2, 3, 2}, {2, 6, 2, 4}, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 1e-12f);
}

TEST(TestGpuConvFwdRefConvMode, MatchesCpuRefAllSpatialRanks)
{
    SKIP_IF_NO_DEVICES();

    const auto runCase = [](const std::vector<int64_t>& xDims,
                            const std::vector<int64_t>& wDims,
                            const std::vector<int64_t>& yDims,
                            const std::vector<int64_t>& strides,
                            const std::vector<int64_t>& dilations,
                            const std::vector<int64_t>& prePad,
                            const std::vector<int64_t>& postPad) {
        Tensor<float> x(xDims);
        Tensor<float> w(wDims);
        Tensor<float> yCpu(yDims);
        Tensor<float> yGpu(yDims);
        fillWithRandomValues(x, -1.0f, 1.0f, 11);
        fillWithRandomValues(w, -1.0f, 1.0f, 22);
        x.memory().hostData();
        w.memory().hostData();

        CpuFpReferenceConvolution::fprop<float, float, float, double>(
            x, w, yCpu, strides, dilations, prePad, postPad, ConvMode::CONVOLUTION);
        GpuFpReferenceConvolution::fprop<float, float, float, double>(x,
                                                                      w,
                                                                      yGpu,
                                                                      strides,
                                                                      dilations,
                                                                      prePad,
                                                                      postPad,
                                                                      1.0,
                                                                      0.0,
                                                                      false,
                                                                      ConvMode::CONVOLUTION);
        assertAllClose(yCpu, yGpu, 1e-5f);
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

TEST(TestGpuConvFwdRefNd, MatchesCpuRefPackedAndNonPacked)
{
    SKIP_IF_NO_DEVICES();

    for(const auto mode : {ConvMode::CROSS_CORRELATION, ConvMode::CONVOLUTION})
    {
        // Grouped 4D spatial (rank 6) with non-packed x and y strides
        const std::vector<int64_t> xDims = {2, 4, 4, 3, 4, 3};
        const std::vector<int64_t> xStrides = {640, 160, 40, 13, 3, 1};
        const std::vector<int64_t> wDims = {6, 2, 2, 2, 3, 2};
        const std::vector<int64_t> yDims = {2, 6, 3, 2, 3, 2};
        const std::vector<int64_t> yStrides = {240, 38, 12, 6, 2, 1};

        Tensor<float> x(xDims, xStrides);
        Tensor<float> w(wDims);
        Tensor<float> yCpu(yDims, yStrides);
        Tensor<float> yGpu(yDims, yStrides);
        fillWithRandomValues(x, -1.0f, 1.0f, 41);
        fillWithRandomValues(w, -1.0f, 1.0f, 42);
        x.memory().hostData();
        w.memory().hostData();

        CpuFpReferenceConvolution::fprop<float, float, float, double>(
            x, w, yCpu, {1, 1, 1, 1}, {1, 1, 1, 1}, {0, 0, 1, 0}, {0, 0, 0, 0}, mode);
        GpuFpReferenceConvolution::fprop<float, float, float, double>(x,
                                                                      w,
                                                                      yGpu,
                                                                      {1, 1, 1, 1},
                                                                      {1, 1, 1, 1},
                                                                      {0, 0, 1, 0},
                                                                      {0, 0, 0, 0},
                                                                      1.0,
                                                                      0.0,
                                                                      false,
                                                                      mode);
        assertAllClose(yCpu, yGpu, 1e-4f);
    }
}

// ============================================================================
// TestGpuConvFwdRefTf32 — TF32 truncation mode.
// Shape tests use full-precision accumulation. This verifies that TF32
// (10-bit mantissa truncation) produces results that differ from full
// precision but remain within acceptable bounds.
// ============================================================================

TEST(TestGpuConvFwdRefTf32, DiffersFromNonTf32)
{
    SKIP_IF_NO_DEVICES();

    // Use values with enough mantissa bits to show TF32 truncation
    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<float> yNoTf32({1, 1, 2, 2});
    Tensor<float> yTf32({1, 1, 2, 2});

    const unsigned int seed = 42;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(wTensor, -1.0f, 1.0f, seed + 1);

    // Regular computation with float accumulation
    GpuFpReferenceConvolution::fprop<float, float, float, float>(
        xTensor, wTensor, yNoTf32, {1, 1}, {1, 1}, {0, 0}, 1.0, 0.0, false);

    // TF32 computation
    GpuFpReferenceConvolution::fprop<float, float, float, float>(
        xTensor, wTensor, yTf32, {1, 1}, {1, 1}, {0, 0}, 1.0, 0.0, true);

    const auto* noTf32Data = yNoTf32.memory().hostData();
    const auto* tf32Data = yTf32.memory().hostData();

    // TF32 results should be close but not identical to full-precision
    bool hasDifference = false;
    for(size_t i = 0; i < 4; ++i)
    {
        if(std::abs(noTf32Data[i] - tf32Data[i]) > 1e-10f)
        {
            hasDifference = true;
        }
        // But should still be close
        ASSERT_NEAR(noTf32Data[i], tf32Data[i], 0.1f)
            << "TF32 too far from full precision at " << i;
    }
    ASSERT_TRUE(hasDifference) << "TF32 should produce different results from full precision";
}

// ============================================================================
// TestGpuConvFwdRefMixedType — mixed input/weight precision.
// Shape tests use the same type for input and weight tensors. These verify
// cross-type combinations (e.g., float input × half weight).
// ============================================================================

TEST(TestGpuConvFwdRefMixedType, FloatInputHalfWeight)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({1, 1, 4, 4});
    Tensor<HalfType> wTensor({1, 1, 3, 3});
    Tensor<float> yCpu({1, 1, 2, 2});
    Tensor<float> yGpu({1, 1, 2, 2});

    compareGpuVsCpuConvFwd<float, HalfType, float, double>(
        xTensor, wTensor, yCpu, yGpu, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 5e-2f, 1.0f);
}

TEST(TestGpuConvFwdRefMixedType, HalfInputFloatWeight)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({1, 1, 4, 4});
    Tensor<float> wTensor({1, 1, 3, 3});
    Tensor<HalfType> yCpu({1, 1, 2, 2});
    Tensor<HalfType> yGpu({1, 1, 2, 2});

    compareGpuVsCpuConvFwd<HalfType, float, HalfType, double>(
        xTensor, wTensor, yCpu, yGpu, {1, 1}, {1, 1}, {0, 0}, {0, 0}, 5e-2f, 1.0f);
}

TEST(TestGpuConvFwdRefMixedType, EightBitInputsFloatOutputMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    Tensor<fp8_e4m3> xTensor({1, 2, 4, 4});
    Tensor<fp8_e5m2> wTensor({2, 2, 3, 3});
    Tensor<float> yCpu({1, 2, 2, 2});
    Tensor<float> yGpu({1, 2, 2, 2});

    const unsigned int seed = 42;
    xTensor.fillWithRandomValues(static_cast<fp8_e4m3>(-1.0f), static_cast<fp8_e4m3>(1.0f), seed);
    wTensor.fillWithRandomValues(
        static_cast<fp8_e5m2>(-1.0f), static_cast<fp8_e5m2>(1.0f), seed + 1);
    xTensor.memory().hostData();
    wTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<fp8_e4m3, fp8_e5m2, float, float>(
        xTensor, wTensor, yCpu, {1, 1}, {1, 1}, {0, 0}, {0, 0});
    GpuFpReferenceConvolution::fprop<fp8_e4m3, fp8_e5m2, float, float>(
        xTensor, wTensor, yGpu, {1, 1}, {1, 1}, {0, 0}, {0, 0});

    assertAllClose(yCpu, yGpu, 1e-4f);
}

// ============================================================================
// TestGpuConvFwdRefShapes — parameterized shape coverage across types
// TEST_P definitions for the fixture classes from the shared header.
// ============================================================================

// Default layout (NCL / NCHW / NCDHW)
TEST_P(TestGpuConvFwdRef1dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef2dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef3dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef1dFp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef2dFp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef3dFp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef1dBfp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef2dBfp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRef3dBfp16, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}

// Channel-last layout (NLC / NHWC / NDHWC)
TEST_P(TestGpuConvFwdRefNlc1dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRefNhwc2dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}
TEST_P(TestGpuConvFwdRefNdhwc3dFp32, MatchesCpuRef)
{
    this->runConvFwdShapeTest();
}

// ============================================================================
// Default layout (NCHW/NCDHW/NCL) instantiations — packed strides, no layout set.
// Quick runs one fp32 case per dimensionality in the quick tier; the fp32 small catalogs (followed
// by the medium catalogs, see below) and the fp16/bfp16 small shapes run in Standard;
// Comprehensive/Full shapes are filtered via --gtest_filter.
// ============================================================================

// fp32
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvFwdRef2dFp32,
                         ::testing::ValuesIn(quickCase(getSmall2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvFwdRef3dFp32,
                         ::testing::ValuesIn(quickCase(getSmall3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuConvFwdRef1dFp32,
                         ::testing::ValuesIn(quickCase(getSmall1dConvCases())),
                         byTag());

// fp16
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef2dFp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef1dFp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef3dFp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// bfp16
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef2dBfp16,
                         ::testing::ValuesIn(getSmall2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef1dBfp16,
                         ::testing::ValuesIn(getSmall1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef3dBfp16,
                         ::testing::ValuesIn(getSmall3dConvCases()),
                         byTag());

// ============================================================================
// Default layout (NCL/NCHW/NCDHW) — standard/comprehensive/full shapes.
// Standard runs the small catalog followed by the medium catalog (concatCases).
// Filter with --gtest_filter="Quick*" for quick runs.
// ============================================================================

// fp32
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef1dFp32,
                         ::testing::ValuesIn(concatCases(getSmall1dConvCases(),
                                                         getMedium1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef2dFp32,
                         ::testing::ValuesIn(concatCases(getSmall2dConvCases(),
                                                         getMedium2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRef3dFp32,
                         ::testing::ValuesIn(concatCases(getSmall3dConvCases(),
                                                         getMedium3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRef1dFp32,
                         ::testing::ValuesIn(getLargeEdge1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRef2dFp32,
                         ::testing::ValuesIn(getLargeEdge2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRef3dFp32,
                         ::testing::ValuesIn(getLargeEdge3dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRef1dFp32,
                         ::testing::ValuesIn(getLargeStress1dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRef2dFp32,
                         ::testing::ValuesIn(getLargeStress2dConvCases()),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRef3dFp32,
                         ::testing::ValuesIn(getLargeStress3dConvCases()),
                         byTag());

// fp16/bfp16: small shapes only (Standard); no Comprehensive/Full instantiation. P1: dtype only
// affects per-element conversion; shape/grid boundaries are covered by fp32.

// ============================================================================
// Channel-last (NLC/NHWC/NDHWC) — standard/comprehensive/full shapes.
// ============================================================================

// fp32 only (P2: stride-only layout; fp16/bfp16 channel-last omitted)
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall1dConvCases(), getMedium1dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall2dConvCases(), getMedium2dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuConvFwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(
                             concatCases(getSmall3dConvCases(), getMedium3dConvCases()))),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuConvFwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeEdge3dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRefNlc1dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress1dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRefNhwc2dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress2dConvCases())),
                         byTag());
INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuConvFwdRefNdhwc3dFp32,
                         ::testing::ValuesIn(withChannelLastLayout(getLargeStress3dConvCases())),
                         byTag());
