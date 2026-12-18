// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRMSNormFwdRefTestFixture.hpp"
#include "QuickCases.hpp"

// --- Valid configurations ---

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::rmsnorm;
using namespace hipdnn_gpu_ref;
using namespace gpu_rmsnorm_ref_test;
using namespace gpu_rmsnorm_fwd_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParams3D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8});
    Tensor<float> scale({1, 4, 8});
    Tensor<float> y({2, 4, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParams4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParams5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 4, 8, 8, 8});
    Tensor<float> y({2, 4, 8, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scale({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> y({2, 4, 8, 8}, TensorLayout::NHWC);

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParamsWithBiasAndInvRms)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y, 1.0e-5, &invRms, &bias));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParamsNormalizeDimTwo4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<float> bias({1, 1, 8, 8});
    Tensor<double> invRms({2, 4, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y, 1.0e-5, &invRms, &bias));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParamsNormalizeDimThree4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 1, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefValidation, AcceptsValidParamsNormalizeDimThree5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 8, 8});
    Tensor<float> y({2, 4, 8, 8, 8});
    Tensor<float> bias({1, 1, 1, 8, 8});
    Tensor<double> invRms({2, 4, 8, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y, 1.0e-5, &invRms, &bias));
}

// --- validateConsistentDimensions() throw paths ---

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnInputRankTooSmall)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({8});
    Tensor<float> scale({8});
    Tensor<float> y({8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y), std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefParity, MatchesCpuRef2D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 16});
    Tensor<float> scale({1, 16});
    Tensor<float> bias({1, 16});
    Tensor<float> yCpu({4, 16});
    Tensor<float> yGpu({4, 16});
    Tensor<double> invRmsCpu({4, 1});
    Tensor<double> invRmsGpu({4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float, double>(
        x, scale, yCpu, 1e-5, &invRmsCpu, &bias);
    GpuFpReferenceRMSNorm::fprop<float, float, float, double>(
        x, scale, yGpu, 1e-5, &invRmsGpu, &bias);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnScaleRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({4, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y), std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnOutputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y), std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnInvRmsRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> invRms({2, 1, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y, 1.0e-5, &invRms),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnBiasRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<float> bias({4, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(
                     x,
                     scale,
                     y,
                     1.0e-5,
                     static_cast<hipdnn_data_sdk::utilities::TensorBase<double>*>(nullptr),
                     &bias),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnInputOutputShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 4});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y), std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnScaleBiasShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<float> bias({1, 1, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(
                     x,
                     scale,
                     y,
                     1.0e-5,
                     static_cast<hipdnn_data_sdk::utilities::TensorBase<double>*>(nullptr),
                     &bias),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnAffineLeadingDimsNotOne)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({2, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y), std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnInvRmsDimsNotDerivedFromInputAndScale)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> invRms({2, 1, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop<float>(
                     x,
                     scale,
                     y,
                     1.0e-5,
                     &invRms,
                     static_cast<hipdnn_data_sdk::utilities::TensorBase<float>*>(nullptr)),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormFwdRefValidation, ThrowsOnNullOperandDims)
{
    const std::vector<int64_t> ioDims{2, 4, 8, 8};
    const std::vector<int64_t> ioStrides{256, 64, 8, 1};
    const std::vector<int64_t> scaleDims{1, 4, 8, 8};
    const std::vector<int64_t> scaleStrides{256, 64, 8, 1};
    const std::vector<int64_t> invRmsDims{2, 1, 1, 1};
    const std::vector<int64_t> invRmsStrides{1, 1, 1, 1};

    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using Operand = GpuFpReferenceRMSNorm::Operand;

    const Operand validInput{DataType::FLOAT, nullptr, &ioDims, &ioStrides};
    const Operand validScale{DataType::FLOAT, nullptr, &scaleDims, &scaleStrides};
    const Operand validOutput{DataType::FLOAT, nullptr, &ioDims, &ioStrides};
    const Operand nullDimsOutput{DataType::FLOAT, nullptr, nullptr, &ioStrides};
    const Operand nullDimsScale{DataType::FLOAT, nullptr, nullptr, &scaleStrides};
    const Operand nullDimsBias{DataType::FLOAT, nullptr, nullptr, &scaleStrides};
    const Operand nullDimsInvRms{DataType::DOUBLE, nullptr, nullptr, &invRmsStrides};
    const Operand validInvRms{DataType::DOUBLE, nullptr, &invRmsDims, &invRmsStrides};

    EXPECT_THROW(
        GpuFpReferenceRMSNorm::fprop(
            validInput, validScale, nullDimsOutput, nullptr, nullptr, DataType::DOUBLE, 1e-5),
        std::invalid_argument);
    EXPECT_THROW(
        GpuFpReferenceRMSNorm::fprop(
            validInput, nullDimsScale, validOutput, nullptr, nullptr, DataType::DOUBLE, 1e-5),
        std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::fprop(validInput,
                                              validScale,
                                              validOutput,
                                              &validInvRms,
                                              &nullDimsBias,
                                              DataType::DOUBLE,
                                              1e-5),
                 std::invalid_argument);
    EXPECT_THROW(
        GpuFpReferenceRMSNorm::fprop(
            validInput, validScale, validOutput, &nullDimsInvRms, nullptr, DataType::DOUBLE, 1e-5),
        std::invalid_argument);
}

// --- High-rank and non-packed/permuted stride parity tests ---

TEST(TestGpuRMSNormFwdRefParity, MatchesCpuRef6DAnd9D)
{
    SKIP_IF_NO_DEVICES();
    const unsigned int seed = getGlobalTestSeed();

    {
        const std::vector<int64_t> dims = {2, 3, 2, 2, 3, 4};
        const std::vector<int64_t> scaleDims = {1, 1, 2, 2, 3, 4};
        const std::vector<int64_t> invRmsDims = {2, 3, 1, 1, 1, 1};
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> bias(scaleDims);
        Tensor<float> yCpu(dims);
        Tensor<float> yGpu(dims);
        Tensor<double> invRmsCpu(invRmsDims);
        Tensor<double> invRmsGpu(invRmsDims);
        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceRMSNorm::forward<float, float, float, double>(
            x, scale, yCpu, 1e-5, &invRmsCpu, &bias);
        GpuFpReferenceRMSNorm::fprop<float, float, float, double>(
            x, scale, yGpu, 1e-5, &invRmsGpu, &bias);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
        assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
    }

    {
        const std::vector<int64_t> dims = {2, 1, 2, 1, 2, 1, 2, 1, 3};
        const std::vector<int64_t> scaleDims = {1, 1, 1, 1, 1, 1, 1, 1, 3};
        const std::vector<int64_t> invRmsDims = {2, 1, 2, 1, 2, 1, 2, 1, 1};
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> yCpu(dims);
        Tensor<float> yGpu(dims);
        Tensor<float> invRmsCpu(invRmsDims);
        Tensor<float> invRmsGpu(invRmsDims);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 3);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 4);
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceRMSNorm::forward<float, float, float, float>(
            x, scale, yCpu, 1e-5, &invRmsCpu, nullptr);
        GpuFpReferenceRMSNorm::fprop<float, float, float, float>(
            x, scale, yGpu, 1e-5, &invRmsGpu, nullptr);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
        assertAllClose(invRmsCpu, invRmsGpu, getTolerance<float>());
    }
}

TEST(TestGpuRMSNormFwdRefParity, MatchesCpuRefNonPackedAndPermutedStrides)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> scaleDims = {1, 1, 4, 5};
    const std::vector<int64_t> invRmsDims = {2, 3, 1, 1};

    const std::vector<int64_t> xStrides = generateStrides(dims, {2, 0, 3, 1});
    const std::vector<int64_t> yStrides = {200, 50, 12, 2};
    const std::vector<int64_t> scaleStrides = {40, 40, 10, 2};
    const std::vector<int64_t> biasStrides
        = generateStrides(scaleDims, TensorLayout::NHWC.strideOrder);
    const std::vector<int64_t> invRmsStrides = {9, 2, 1, 1};

    Tensor<float> x(dims, xStrides);
    Tensor<float> scale(scaleDims, scaleStrides);
    Tensor<float> bias(scaleDims, biasStrides);
    Tensor<float> yCpu(dims, yStrides);
    Tensor<float> yGpu(dims, yStrides);
    Tensor<double> invRmsCpu(invRmsDims, invRmsStrides);
    Tensor<double> invRmsGpu(invRmsDims, invRmsStrides);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float, double>(
        x, scale, yCpu, 1e-5, &invRmsCpu, &bias);
    GpuFpReferenceRMSNorm::fprop<float, float, float, double>(
        x, scale, yGpu, 1e-5, &invRmsGpu, &bias);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
}

TEST(TestGpuRMSNormFwdRefParity, MatchesCpuRefBatchExceedingMaxGrid)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t LEAD_COUNT = 65537;
    Tensor<float> x({LEAD_COUNT, 2});
    Tensor<float> scale({1, 2});
    Tensor<float> yCpu({LEAD_COUNT, 2});
    Tensor<float> yGpu({LEAD_COUNT, 2});
    Tensor<double> invRmsCpu({LEAD_COUNT, 1});
    Tensor<double> invRmsGpu({LEAD_COUNT, 1});

    auto* xHost = x.memory().hostData();
    for(int64_t b = 0; b < LEAD_COUNT; ++b)
    {
        const float base = static_cast<float>((b % 11) - 5) * 0.1f;
        xHost[2 * b] = base;
        xHost[(2 * b) + 1] = base + 1.0f;
    }
    x.memory().markHostModified();

    auto* scaleHost = scale.memory().hostData();
    scaleHost[0] = 1.25f;
    scaleHost[1] = -0.75f;
    scale.memory().markHostModified();

    CpuFpReferenceRMSNorm::forward<float, float, float, double>(x, scale, yCpu, 1e-5, &invRmsCpu);
    GpuFpReferenceRMSNorm::fprop<float, float, float, double>(x, scale, yGpu, 1e-5, &invRmsGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
}

TEST(TestGpuRMSNormFwdRefParity, MatchesCpuRefSplitRanksExceedingInlineCapacity)
{
    SKIP_IF_NO_DEVICES();

    struct SplitRankCase
    {
        std::vector<int64_t> dims;
        int64_t normalizedDimCount;
    };

    const std::vector<SplitRankCase> cases = {
        {{2, 1, 2, 1, 2, 1, 2, 1, 2, 3}, 1}, // 9 + 1
        {{3, 2, 1, 2, 1, 2, 1, 2, 1, 2}, 9}, // 1 + 9
        {{2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 3}, 2}, // 9 + 2
        {{2, 3, 2, 1, 2, 1, 2, 1, 2, 1, 2}, 9}, // 2 + 9
    };

    const auto makeNonPackedStrides = [](const std::vector<int64_t>& shape) {
        auto strides = generateStrides(shape);
        for(auto& s : strides)
        {
            s *= 2;
        }
        if(!strides.empty())
        {
            strides[0] += 7;
        }
        return strides;
    };

    unsigned int seed = getGlobalTestSeed();
    for(const auto& tc : cases)
    {
        const size_t rank = tc.dims.size();
        const size_t leadRank = rank - static_cast<size_t>(tc.normalizedDimCount);

        std::vector<int64_t> scaleDims(rank, 1);
        std::vector<int64_t> invRmsDims(rank, 1);
        for(size_t i = 0; i < leadRank; ++i)
        {
            invRmsDims[i] = tc.dims[i];
        }
        for(size_t i = leadRank; i < rank; ++i)
        {
            scaleDims[i] = tc.dims[i];
        }

        const auto ioStrides = makeNonPackedStrides(tc.dims);
        const auto scaleStrides = makeNonPackedStrides(scaleDims);
        const auto invRmsStrides = makeNonPackedStrides(invRmsDims);

        Tensor<float> x(tc.dims, ioStrides);
        Tensor<float> scale(scaleDims, scaleStrides);
        Tensor<float> bias(scaleDims, scaleStrides);
        Tensor<float> yCpu(tc.dims, ioStrides);
        Tensor<float> yGpu(tc.dims, ioStrides);
        Tensor<double> invRmsCpu(invRmsDims, invRmsStrides);
        Tensor<double> invRmsGpu(invRmsDims, invRmsStrides);

        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
        seed += 3;
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceRMSNorm::forward<float, float, float, double>(
            x, scale, yCpu, 1e-5, &invRmsCpu, &bias);
        GpuFpReferenceRMSNorm::fprop<float, float, float, double>(
            x, scale, yGpu, 1e-5, &invRmsGpu, &bias);

        assertAllClose(yCpu, yGpu, getTolerance<float>());
        assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
    }
}

// --- Mixed type tests ---

TEST(TestGpuRMSNormFwdRefMixedType, FloatInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, HalfType, float, double>(
        xTensor, scaleTensor, yCpu, 1e-5);

    GpuFpReferenceRMSNorm::fprop<float, HalfType, float, double>(xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormFwdRefMixedType, HalfInputFloatScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> yCpu({2, 3, 4, 4});
    Tensor<HalfType> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<HalfType, float, HalfType, double>(
        xTensor, scaleTensor, yCpu, 1e-5);

    GpuFpReferenceRMSNorm::fprop<HalfType, float, HalfType, double>(
        xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<HalfType>());
}

TEST(TestGpuRMSNormFwdRefMixedType, HalfInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> yCpu({2, 3, 4, 4});
    Tensor<HalfType> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<HalfType, HalfType, HalfType>(xTensor, scaleTensor, yCpu, 1e-5);
    GpuFpReferenceRMSNorm::fprop<HalfType, HalfType, HalfType>(xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<HalfType>());
}

TEST(TestGpuRMSNormFwdRefMixedType, BfloatInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> scaleTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<BFloat16Type, BFloat16Type, float, double>(
        xTensor, scaleTensor, yCpu, 1e-5);

    GpuFpReferenceRMSNorm::fprop<BFloat16Type, BFloat16Type, float, double>(
        xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormFwdRefMixedType, BfloatInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<BFloat16Type> yCpu({2, 3, 4, 4});
    Tensor<BFloat16Type> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<BFloat16Type, HalfType, BFloat16Type, double>(
        xTensor, scaleTensor, yCpu, 1e-5);
    GpuFpReferenceRMSNorm::fprop<BFloat16Type, HalfType, BFloat16Type, double>(
        xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<BFloat16Type>());
}

// --- Optional argument tests ---

TEST(TestGpuRMSNormFwdRefOptionalArgs, WithBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<float> biasTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float>(
        xTensor,
        scaleTensor,
        yCpu,
        1e-5,
        static_cast<hipdnn_data_sdk::utilities::TensorBase<double>*>(nullptr),
        &biasTensor);
    GpuFpReferenceRMSNorm::fprop<float, float, float>(
        xTensor,
        scaleTensor,
        yGpu,
        1e-5,
        static_cast<hipdnn_data_sdk::utilities::TensorBase<double>*>(nullptr),
        &biasTensor);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormFwdRefOptionalArgs, WithInvRms)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});
    Tensor<double> invRmsCpu({2, 1, 1, 1});
    Tensor<double> invRmsGpu({2, 1, 1, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float>(
        xTensor, scaleTensor, yCpu, 1e-5, &invRmsCpu, nullptr);
    GpuFpReferenceRMSNorm::fprop<float, float, float>(
        xTensor, scaleTensor, yGpu, 1e-5, &invRmsGpu, nullptr);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
}

// -- Channel-last layout tests ---

TEST(TestGpuRMSNormFwdRefChannelLast, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float>(xTensor, scaleTensor, yCpu, 1e-5);
    GpuFpReferenceRMSNorm::fprop<float, float, float>(xTensor, scaleTensor, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormFwdRefChannelLast, MatchesCpuRefWithBiasAndInvRms)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> biasTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<double> invRmsCpu({2, 1, 1, 1}, TensorLayout::NHWC);
    Tensor<double> invRmsGpu({2, 1, 1, 1}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float>(
        xTensor, scaleTensor, yCpu, 1e-5, &invRmsCpu, &biasTensor);
    GpuFpReferenceRMSNorm::fprop<float, float, float>(
        xTensor, scaleTensor, yGpu, 1e-5, &invRmsGpu, &biasTensor);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(invRmsCpu, invRmsGpu, getTolerance<double>());
}

// --- Test suite instantiations ---

using TestGpuRMSNormFwdRef4DFp32 = RMSNormFwdTestSuite<float>;
using TestGpuRMSNormFwdRef4DFp16 = RMSNormFwdTestSuite<HalfType>;
using TestGpuRMSNormFwdRef4DBfp16 = RMSNormFwdTestSuite<BFloat16Type>;
using TestGpuRMSNormFwdRef5DFp32 = RMSNormFwdTestSuite<float>;
using TestGpuRMSNormFwdRef5DFp16 = RMSNormFwdTestSuite<HalfType>;
using TestGpuRMSNormFwdRef5DBfp16 = RMSNormFwdTestSuite<BFloat16Type>;

TEST_P(TestGpuRMSNormFwdRef4DFp32, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}
TEST_P(TestGpuRMSNormFwdRef4DFp16, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}
TEST_P(TestGpuRMSNormFwdRef4DBfp16, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}
TEST_P(TestGpuRMSNormFwdRef5DFp32, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}
TEST_P(TestGpuRMSNormFwdRef5DFp16, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}
TEST_P(TestGpuRMSNormFwdRef5DBfp16, MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}

// ============================================================================
// 4D (NCHW/NHWC) tests
// ============================================================================

// --- Standard: fp32 small + medium shapes, reduced precision on small shapes ---

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef4DFp16,
                         ::testing::ValuesIn(getRMSnormSmall4DTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef4DBfp16,
                         ::testing::ValuesIn(getRMSnormSmall4DTestCases()));

// P1 (dtype orthogonality): fp32 runs the small catalog followed by the medium catalog; reduced
// precision is covered by the small-shape run.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef4DFp32,
                         ::testing::ValuesIn(concatCases(getRMSnormSmall4DTestCases(),
                                                         getRMSnormMedium4DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormFwdRef4DFp32,
                         ::testing::ValuesIn(getRMSnormLarge4DTestCases()));

// ============================================================================
// 5D (NCDHW/NDHWC) shape tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef5DFp16,
                         ::testing::ValuesIn(getRMSnormSmall5DTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef5DBfp16,
                         ::testing::ValuesIn(getRMSnormSmall5DTestCases()));

// P1 (dtype orthogonality): fp32 runs the small catalog followed by the medium catalog; reduced
// precision is covered by the small-shape run.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormFwdRef5DFp32,
                         ::testing::ValuesIn(concatCases(getRMSnormSmall5DTestCases(),
                                                         getRMSnormMedium5DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormFwdRef5DFp32,
                         ::testing::ValuesIn(getRMSnormLarge5DTestCases()));

// ============================================================================
// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*TestGpuRMSNormFwdRefEdgeCaseValidation* flags.
// ============================================================================

TEST(TestGpuRMSNormFwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize
        = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>() - 1;
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> y({outerSize, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>();
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> y({outerSize, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::fprop<float>(x, scale, y));
}

TEST(TestGpuRMSNormFwdRefEdgeCaseValidation, DISABLED_BeyondInt32InnerSizeIfMemoryAllows)
{
    SKIP_IF_NO_DEVICES();

    size_t freeBytes = 0;
    size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    constexpr int64_t OUTER_SIZE = 1;
    // NOTE: INNER_SIZE in this test should be 2^32+1, but is reduced here due to
    // slow CPU fill/reference functions. Revisit once rocRAND-based GPU fill and
    // golden references for large tensors are available.
    constexpr int64_t INNER_SIZE = 100000000; // 100 million elements

    Tensor<float> x({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> scale({1, 1, 1, INNER_SIZE});
    Tensor<float> yCpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> yGpu({OUTER_SIZE, 1, 1, INNER_SIZE});

    // Calculate the required memory for input, scale, and output tensors
    const size_t requiredBytes
        = (x.elementCount() + scale.elementCount() + yGpu.elementCount()) * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    x.memory().hostData();
    scale.memory().hostData();

    CpuFpReferenceRMSNorm::forward<float, float, float, double>(x, scale, yCpu, 1e-5);
    GpuFpReferenceRMSNorm::fprop<float, float, float, double>(x, scale, yGpu, 1e-5);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

using TestGpuRMSNormFwdRefEdgeCaseValidationFp32 = RMSNormFwdTestSuite<float>;

TEST_P(TestGpuRMSNormFwdRefEdgeCaseValidationFp32, DISABLED_MatchesCpuRef)
{
    this->runRMSNormFwdTest();
}

INSTANTIATE_TEST_SUITE_P(SkinnyModerate,
                         TestGpuRMSNormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormSkinnyModerateTestCases()));

INSTANTIATE_TEST_SUITE_P(PowerOfTwo,
                         TestGpuRMSNormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormPowerOfTwoTestCases()));

INSTANTIATE_TEST_SUITE_P(
    SkinnyInt32Scale, TestGpuRMSNormFwdRefEdgeCaseValidationFp32, ::testing::ValuesIn([]() {
        return getRMSnormSkinnyInt32ScaleTestCases(
            getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>());
    }()));

INSTANTIATE_TEST_SUITE_P(InnerSizeInt32Boundary,
                         TestGpuRMSNormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormInnerSizeInt32BoundaryTestCases()));
