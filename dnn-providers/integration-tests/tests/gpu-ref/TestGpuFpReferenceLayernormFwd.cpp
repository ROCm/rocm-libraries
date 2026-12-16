// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuLayernormFwdRefTestFixture.hpp"
#include "QuickCases.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <stdexcept>

// --- Valid configurations ---

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::layernorm;
using namespace hipdnn_gpu_ref;
using namespace gpu_layernorm_ref_test;
using namespace gpu_layernorm_fwd_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParams4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_NO_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParams5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 4, 8, 8, 8});
    Tensor<float> bias({1, 4, 8, 8, 8});
    Tensor<float> y({2, 4, 8, 8, 8});

    EXPECT_NO_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 4));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scale({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> bias({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> y({2, 4, 8, 8}, TensorLayout::NHWC);

    EXPECT_NO_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParamsWithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> mean({2, 1, 1, 1});
    Tensor<double> rstd({2, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceLayernorm::fprop<float>(
        x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3, &mean, &rstd));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParams4NormalizeDimTwoD)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 8, 8});
    Tensor<float> bias({1, 1, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> mean({2, 4, 1, 1});
    Tensor<double> rstd({2, 4, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceLayernorm::fprop<float>(
        x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 2, &mean, &rstd));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParamsNormalizeDimThree4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 1, 8});
    Tensor<float> bias({1, 1, 1, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> mean({2, 4, 8, 1});
    Tensor<double> rstd({2, 4, 8, 1});

    EXPECT_NO_THROW(GpuFpReferenceLayernorm::fprop<float>(
        x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 1, &mean, &rstd));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParamsNormalizeDimThree5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 8, 8});
    Tensor<float> bias({1, 1, 1, 8, 8});
    Tensor<float> y({2, 4, 8, 8, 8});
    Tensor<double> mean({2, 4, 8, 1, 1});
    Tensor<double> rstd({2, 4, 8, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceLayernorm::fprop<float>(
        x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 2, &mean, &rstd));
}

TEST(TestGpuLayernormFwdRefValidation, AcceptsValidParamsNormalizeDimFour5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 1, 8});
    Tensor<float> bias({1, 1, 1, 1, 8});
    Tensor<float> y({2, 4, 8, 8, 8});
    Tensor<double> mean({2, 4, 8, 8, 1});
    Tensor<double> rstd({2, 4, 8, 8, 1});

    EXPECT_NO_THROW(GpuFpReferenceLayernorm::fprop<float>(
        x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 1, &mean, &rstd));
}

// --- validateConsistentDimensions() throw paths ---

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnEmptyRank)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x(std::vector<int64_t>{});
    Tensor<float> scale(std::vector<int64_t>{});
    Tensor<float> bias(std::vector<int64_t>{});
    Tensor<float> y(std::vector<int64_t>{});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 1),
        std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnNormalizedDimCountOutOfRange)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 0),
        std::invalid_argument);
    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 5),
        std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRef1D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({16});
    Tensor<float> scale({16});
    Tensor<float> bias({16});
    Tensor<float> yCpu({16});
    Tensor<float> yGpu({16});
    Tensor<float> meanCpu({1});
    Tensor<float> meanGpu({1});
    Tensor<float> rstdCpu({1});
    Tensor<float> rstdGpu({1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanCpu, &rstdCpu);
    GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<float>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRef2DWithRankShorterAffineAndStat)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 12});
    Tensor<float> scale({12});
    Tensor<float> bias({12});
    Tensor<float> yCpu({4, 12});
    Tensor<float> yGpu({4, 12});
    Tensor<float> meanCpu({4});
    Tensor<float> meanGpu({4});
    Tensor<float> rstdCpu({4});
    Tensor<float> rstdGpu({4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanCpu, &rstdCpu);
    GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<float>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRef3DAnd6DAnd9D)
{
    SKIP_IF_NO_DEVICES();
    const unsigned int seed = getGlobalTestSeed();

    {
        Tensor<float> x({2, 4, 8});
        Tensor<float> scale({1, 4, 8});
        Tensor<float> bias({1, 4, 8});
        Tensor<float> yCpu({2, 4, 8});
        Tensor<float> yGpu({2, 4, 8});
        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 2);
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 2);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }

    {
        Tensor<float> x({2, 3, 2, 2, 3, 4});
        Tensor<float> scale({1, 1, 2, 2, 3, 4});
        Tensor<float> bias({1, 1, 2, 2, 3, 4});
        Tensor<float> yCpu({2, 3, 2, 2, 3, 4});
        Tensor<float> yGpu({2, 3, 2, 2, 3, 4});
        Tensor<double> meanCpu({2, 3, 1, 1, 1, 1});
        Tensor<double> meanGpu({2, 3, 1, 1, 1, 1});
        Tensor<double> rstdCpu({2, 3, 1, 1, 1, 1});
        Tensor<double> rstdGpu({2, 3, 1, 1, 1, 1});
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 3);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 4);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 5);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float, float, float, double>(
            x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 4, &meanCpu, &rstdCpu);
        GpuFpReferenceLayernorm::fprop<float, float, float, double>(
            x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 4, &meanGpu, &rstdGpu);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
        assertAllClose(meanCpu, meanGpu, getTolerance<double>());
        assertAllClose(rstdCpu, rstdGpu, getTolerance<double>());
    }

    {
        const std::vector<int64_t> dims = {2, 1, 2, 1, 2, 1, 2, 1, 3};
        const std::vector<int64_t> scaleDims = {1, 1, 1, 1, 1, 1, 1, 1, 3};
        const std::vector<int64_t> statDims = {2, 1, 2, 1, 2, 1, 2, 1, 1};
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> bias(scaleDims);
        Tensor<float> yCpu(dims);
        Tensor<float> yGpu(dims);
        Tensor<float> meanCpu(statDims);
        Tensor<float> meanGpu(statDims);
        Tensor<float> rstdCpu(statDims);
        Tensor<float> rstdGpu(statDims);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 6);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 7);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 8);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
            x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanCpu, &rstdCpu);
        GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
            x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanGpu, &rstdGpu);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
        assertAllClose(meanCpu, meanGpu, getTolerance<float>());
        assertAllClose(rstdCpu, rstdGpu, getTolerance<float>());
    }
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnScaleMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 4, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3),
        std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnBiasMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 4, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3),
        std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnOutputMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 4, 8});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3),
        std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnMeanMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> mean({4, 1, 1, 1});
    Tensor<double> rstd({2, 1, 1, 1});

    EXPECT_THROW(GpuFpReferenceLayernorm::fprop<float>(
                     x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3, &mean, &rstd),
                 std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnRstdMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<double> mean({2, 1, 1, 1});
    Tensor<double> rstd({4, 1, 1, 1});

    EXPECT_THROW(GpuFpReferenceLayernorm::fprop<float>(
                     x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3, &mean, &rstd),
                 std::invalid_argument);
}

TEST(TestGpuLayernormFwdRefValidation, ThrowsOnNormalizedDimCountMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> bias({1, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 8});

    EXPECT_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 2),
        std::invalid_argument);
}

// --- Non-packed, permuted, and independent-stride parity tests ---

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRefNonPackedAndPermutedStrides)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> affineDims = {1, 1, 4, 5};
    const std::vector<int64_t> statDims = {2, 3, 1, 1};

    // Permuted + padded strides across all operands independently
    const std::vector<int64_t> xStrides = generateStrides(dims, {2, 0, 3, 1});
    const std::vector<int64_t> yStrides = {200, 50, 12, 2};
    const std::vector<int64_t> scaleStrides = {40, 40, 10, 2};
    const std::vector<int64_t> biasStrides
        = generateStrides(affineDims, TensorLayout::NHWC.strideOrder);
    const std::vector<int64_t> meanStrides = {9, 2, 1, 1};
    const std::vector<int64_t> rstdStrides = {1, 4, 1, 1};

    Tensor<float> x(dims, xStrides);
    Tensor<float> scale(affineDims, scaleStrides);
    Tensor<float> bias(affineDims, biasStrides);
    Tensor<float> yCpu(dims, yStrides);
    Tensor<float> yGpu(dims, yStrides);
    Tensor<double> meanCpu(statDims, meanStrides);
    Tensor<double> meanGpu(statDims, meanStrides);
    Tensor<double> rstdCpu(statDims, rstdStrides);
    Tensor<double> rstdGpu(statDims, rstdStrides);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, double>(
        x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 2, &meanCpu, &rstdCpu);
    GpuFpReferenceLayernorm::fprop<float, float, float, double>(
        x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 2, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<double>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<double>());
}

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRefSplitRanksExceedingInlineCapacity)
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
        const size_t batchRank = rank - static_cast<size_t>(tc.normalizedDimCount);

        std::vector<int64_t> affineDims(rank, 1);
        std::vector<int64_t> statDims(rank, 1);
        for(size_t i = 0; i < batchRank; ++i)
        {
            statDims[i] = tc.dims[i];
        }
        for(size_t i = batchRank; i < rank; ++i)
        {
            affineDims[i] = tc.dims[i];
        }

        const auto ioStrides = makeNonPackedStrides(tc.dims);
        const auto affineStrides = makeNonPackedStrides(affineDims);
        const auto statStrides = makeNonPackedStrides(statDims);

        Tensor<float> x(tc.dims, ioStrides);
        Tensor<float> scale(affineDims, affineStrides);
        Tensor<float> bias(affineDims, affineStrides);
        Tensor<float> yCpu(tc.dims, ioStrides);
        Tensor<float> yGpu(tc.dims, ioStrides);
        Tensor<double> meanCpu(statDims, statStrides);
        Tensor<double> meanGpu(statDims, statStrides);
        Tensor<double> rstdCpu(statDims, statStrides);
        Tensor<double> rstdGpu(statDims, statStrides);

        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
        seed += 3;
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float, float, float, double>(x,
                                                                    &scale,
                                                                    &bias,
                                                                    yCpu,
                                                                    LAYERNORM_DEFAULT_EPSILON,
                                                                    tc.normalizedDimCount,
                                                                    &meanCpu,
                                                                    &rstdCpu);
        GpuFpReferenceLayernorm::fprop<float, float, float, double>(x,
                                                                    &scale,
                                                                    &bias,
                                                                    yGpu,
                                                                    LAYERNORM_DEFAULT_EPSILON,
                                                                    tc.normalizedDimCount,
                                                                    &meanGpu,
                                                                    &rstdGpu);

        assertAllClose(yCpu, yGpu, getTolerance<float>(), "y");
        assertAllClose(meanCpu, meanGpu, getTolerance<double>(), "mean");
        assertAllClose(rstdCpu, rstdGpu, getTolerance<double>(), "rstd");
    }
}

TEST(TestGpuLayernormFwdRefParity, MatchesCpuRefBatchExceedingMaxGrid)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t BATCH_COUNT = 65537;
    Tensor<float> x({BATCH_COUNT, 2});
    Tensor<float> scale({1, 2});
    Tensor<float> bias({1, 2});
    Tensor<float> yCpu({BATCH_COUNT, 2});
    Tensor<float> yGpu({BATCH_COUNT, 2});
    Tensor<float> meanCpu({BATCH_COUNT, 1});
    Tensor<float> meanGpu({BATCH_COUNT, 1});
    Tensor<float> rstdCpu({BATCH_COUNT, 1});
    Tensor<float> rstdGpu({BATCH_COUNT, 1});

    auto* xHost = x.memory().hostData();
    for(int64_t b = 0; b < BATCH_COUNT; ++b)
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

    auto* biasHost = bias.memory().hostData();
    biasHost[0] = 0.1f;
    biasHost[1] = -0.2f;
    bias.memory().markHostModified();

    CpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanCpu, &rstdCpu);
    GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
        x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 1, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<float>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefParity, LargeOffsetAndLargeExtentMatchDoubleAccumulation)
{
    SKIP_IF_NO_DEVICES();

    constexpr double EPSILON = 1e-5;

    // Large-offset small-variance case where float-only accumulation collapses variance.
    {
        Tensor<float> x({1, 2});
        Tensor<float> scale({1, 2});
        Tensor<float> bias({1, 2});
        Tensor<float> yCpu({1, 2});
        Tensor<float> yGpu({1, 2});

        x.setHostValue(100000.0f, 0, 0);
        x.setHostValue(100000.0078125f, 0, 1);
        scale.fillWithValue(1.0f);
        bias.fillWithValue(0.0f);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float, float, float, double, double>(
            x, &scale, &bias, yCpu, EPSILON, 1);
        GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
            x, &scale, &bias, yGpu, EPSILON, 1);

        assertAllClose(yCpu, yGpu, 1e-4f, "y");
    }

    // Large-extent case (> 4096) with constant large offset + small deterministic oscillation.
    {
        constexpr int64_t BATCH = 2;
        constexpr int64_t EXTENT = 16384;
        Tensor<float> x({BATCH, EXTENT});
        Tensor<float> scale({1, EXTENT});
        Tensor<float> bias({1, EXTENT});
        Tensor<float> yCpu({BATCH, EXTENT});
        Tensor<float> yGpu({BATCH, EXTENT});

        for(int64_t r = 0; r < BATCH; ++r)
        {
            for(int64_t c = 0; c < EXTENT; ++c)
            {
                x.setHostValue(1000.0f + (((r + c) % 2 == 0) ? 0.015625f : -0.015625f), r, c);
            }
        }
        scale.fillWithValue(1.0f);
        bias.fillWithValue(0.0f);
        x.memory().hostData();
        scale.memory().hostData();
        bias.memory().hostData();

        CpuFpReferenceLayernorm::fprop<float, float, float, double, double>(
            x, &scale, &bias, yCpu, EPSILON, 1);
        GpuFpReferenceLayernorm::fprop<float, float, float, float, float>(
            x, &scale, &bias, yGpu, EPSILON, 1);

        assertAllClose(yCpu, yGpu, 1e-4f, "y");
    }
}

// --- Mixed type tests ---

TEST(TestGpuLayernormFwdRefMixedType, FloatInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> biasTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(
        biasTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, HalfType, float, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<float, HalfType, float, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefMixedType, HalfInputFloatScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<float> biasTensor({1, 3, 4, 4});
    Tensor<HalfType> yCpu({2, 3, 4, 4});
    Tensor<HalfType> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<HalfType, float, HalfType, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<HalfType, float, HalfType, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<HalfType>());
}

TEST(TestGpuLayernormFwdRefMixedType, HalfInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> biasTensor({1, 3, 4, 4});
    Tensor<HalfType> yCpu({2, 3, 4, 4});
    Tensor<HalfType> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(
        biasTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<HalfType, HalfType, HalfType, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<HalfType, HalfType, HalfType, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<HalfType>());
}

TEST(TestGpuLayernormFwdRefMixedType, BfloatInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> scaleTensor({1, 3, 4, 4});
    Tensor<BFloat16Type> biasTensor({1, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 4});
    Tensor<float> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);
    fillWithRandomValues(
        biasTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<BFloat16Type, BFloat16Type, float, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<BFloat16Type, BFloat16Type, float, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefMixedType, BfloatInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> biasTensor({1, 3, 4, 4});
    Tensor<BFloat16Type> yCpu({2, 3, 4, 4});
    Tensor<BFloat16Type> yGpu({2, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(
        biasTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<BFloat16Type, HalfType, BFloat16Type, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<BFloat16Type, HalfType, BFloat16Type, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<BFloat16Type>());
}

// --- Optional argument tests ---

TEST(TestGpuLayernormFwdRefOptionalArgs, WithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8});
    Tensor<float> scaleTensor({1, 4, 8, 8});
    Tensor<float> biasTensor({1, 4, 8, 8});
    Tensor<float> yCpu({2, 4, 8, 8});
    Tensor<float> yGpu({2, 4, 8, 8});
    Tensor<double> meanCpu({2, 1, 1, 1});
    Tensor<double> meanGpu({2, 1, 1, 1});
    Tensor<double> rstdCpu({2, 1, 1, 1});
    Tensor<double> rstdGpu({2, 1, 1, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3, &meanCpu, &rstdCpu);

    GpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<double>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<double>());
}

// -- Channel-last layout tests ---

TEST(TestGpuLayernormFwdRefChannelLast, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> biasTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);

    GpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuLayernormFwdRefChannelLast, MatchesCpuRefWithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> biasTensor({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<double> meanCpu({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<double> meanGpu({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<double> rstdCpu({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<double> rstdGpu({2, 4, 1, 1}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yCpu, LAYERNORM_DEFAULT_EPSILON, 2, &meanCpu, &rstdCpu);

    GpuFpReferenceLayernorm::fprop<float, float, float, double>(
        xTensor, &scaleTensor, &biasTensor, yGpu, LAYERNORM_DEFAULT_EPSILON, 2, &meanGpu, &rstdGpu);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
    assertAllClose(meanCpu, meanGpu, getTolerance<double>());
    assertAllClose(rstdCpu, rstdGpu, getTolerance<double>());
}

// --- Test suite instantiations ---

using TestGpuLayernormFwdRef4DFp32 = LayernormFwdTestSuite<float, float, float, double>;
using TestGpuLayernormFwdRef4DFp16 = LayernormFwdTestSuite<HalfType, HalfType, HalfType, double>;
using TestGpuLayernormFwdRef4DBfp16
    = LayernormFwdTestSuite<BFloat16Type, BFloat16Type, BFloat16Type, double>;
using TestGpuLayernormFwdRef5DFp32 = LayernormFwdTestSuite<float, float, float, double>;
using TestGpuLayernormFwdRef5DFp16 = LayernormFwdTestSuite<HalfType, HalfType, HalfType, double>;
using TestGpuLayernormFwdRef5DBfp16
    = LayernormFwdTestSuite<BFloat16Type, BFloat16Type, BFloat16Type, double>;

TEST_P(TestGpuLayernormFwdRef4DFp32, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}
TEST_P(TestGpuLayernormFwdRef4DFp16, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}
TEST_P(TestGpuLayernormFwdRef4DBfp16, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}
TEST_P(TestGpuLayernormFwdRef5DFp32, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}
TEST_P(TestGpuLayernormFwdRef5DFp16, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}
TEST_P(TestGpuLayernormFwdRef5DBfp16, MatchesCpuRef)
{
    this->runLayernormFwdTest();
}

// ============================================================================
// 4D (NCHW/NHWC) tests
// ============================================================================

// --- Standard: fp32 small + medium shapes, reduced precision on small shapes ---

// P1 (dtype orthogonality): reduced-precision runs use the minimal dtype catalog in the standard
// tier (small shapes); fp32 runs the small catalog followed by the medium catalog.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef4DFp16,
                         ::testing::ValuesIn(getLayernormSmall4DDtypeTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef4DBfp16,
                         ::testing::ValuesIn(getLayernormSmall4DDtypeTestCases()));

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef4DFp32,
                         ::testing::ValuesIn(concatCases(getLayernormSmall4DTestCases(),
                                                         getLayernormMedium4DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormFwdRef4DFp32,
                         ::testing::ValuesIn(getLayernormLarge4DTestCases()));

// ============================================================================
// 5D (NCDHW/NDHWC) shape tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuLayernormFwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormSmall5DTestCases()));
// P1 (dtype orthogonality): reduced-precision runs use the minimal dtype catalog in the standard
// tier (small shapes); fp32 runs the small (StandardSmall) and medium (Standard) catalogs.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef5DFp16,
                         ::testing::ValuesIn(getLayernormSmall5DDtypeTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef5DBfp16,
                         ::testing::ValuesIn(getLayernormSmall5DDtypeTestCases()));

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormFwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormMedium5DTestCases()));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormFwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormLarge5DTestCases()));

// ============================================================================
// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*TestGpuLayernormFwdRefEdgeCaseValidation* flags.
// ============================================================================

namespace
{

int64_t getMaxOuterSizeForCurrentDevice()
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

    return static_cast<int64_t>(props.maxGridSize[0]);
}

} // namespace

TEST(TestGpuLayernormFwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxOuterSizeForCurrentDevice() - 1;
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> bias({1, 1, 1, 1});
    Tensor<float> y({outerSize, 1, 1, 1});

    EXPECT_NO_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3));
}

TEST(TestGpuLayernormFwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxOuterSizeForCurrentDevice();
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> bias({1, 1, 1, 1});
    Tensor<float> y({outerSize, 1, 1, 1});

    EXPECT_NO_THROW(
        GpuFpReferenceLayernorm::fprop<float>(x, &scale, &bias, y, LAYERNORM_DEFAULT_EPSILON, 3));
}

TEST(TestGpuLayernormFwdRefEdgeCaseValidation, DISABLED_BeyondInt32InnerSizeIfMemoryAllows)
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
    Tensor<float> bias({1, 1, 1, INNER_SIZE});
    Tensor<float> yCpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> yGpu({OUTER_SIZE, 1, 1, INNER_SIZE});

    // Calculate the required memory for input, scale, and output tensors
    const size_t requiredBytes
        = (x.elementCount() + scale.elementCount() + bias.elementCount() + yGpu.elementCount())
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();

    CpuFpReferenceLayernorm::fprop<float, float, float, double>(
        x, &scale, &bias, yCpu, LAYERNORM_DEFAULT_EPSILON, 3);
    GpuFpReferenceLayernorm::fprop<float, float, float, double>(
        x, &scale, &bias, yGpu, LAYERNORM_DEFAULT_EPSILON, 3);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

using TestGpuLayernormFwdRefEdgeCaseValidationFp32
    = LayernormFwdTestSuite<float, float, float, double>;

TEST_P(TestGpuLayernormFwdRefEdgeCaseValidationFp32, DISABLED_MatchesCpuRef)
{
    this->runLayernormFwdTest();
}

INSTANTIATE_TEST_SUITE_P(SkinnyModerate,
                         TestGpuLayernormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormSkinnyModerateTestCases()));

INSTANTIATE_TEST_SUITE_P(PowerOfTwo,
                         TestGpuLayernormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormPowerOfTwoTestCases()));

INSTANTIATE_TEST_SUITE_P(
    SkinnyInt32Scale, TestGpuLayernormFwdRefEdgeCaseValidationFp32, ::testing::ValuesIn([]() {
        return getLayernormSkinnyInt32ScaleTestCases(getMaxOuterSizeForCurrentDevice());
    }()));

INSTANTIATE_TEST_SUITE_P(InnerSizeInt32Boundary,
                         TestGpuLayernormFwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormInnerSizeInt32BoundaryTestCases()));
