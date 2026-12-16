// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuLayernormBwdRefTestFixture.hpp"
#include "QuickCases.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <stdexcept>

// --- Valid configurations ---

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::layernorm;
using namespace hipdnn_gpu_ref;
using namespace gpu_layernorm_ref_test;
using namespace gpu_layernorm_bwd_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParams4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParams5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8, 8});
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 4, 8, 8, 8});
    Tensor<float> dx({2, 4, 8, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 4)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scale({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dx({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscale({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dbias({1, 4, 8, 8}, TensorLayout::NHWC);

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParamsWithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});
    Tensor<double> mean({2, 1, 1, 1});
    Tensor<double> rstd({2, 1, 1, 1});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 3)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParams4NormalizeDimTwoD)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 1, 8, 8});
    Tensor<float> dbias({1, 1, 8, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 2)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParamsNormalizeDimThree4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 1, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 1, 1, 8});
    Tensor<float> dbias({1, 1, 1, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParamsNormalizeDimThree5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8, 8});
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 8, 8});
    Tensor<float> dx({2, 4, 8, 8, 8});
    Tensor<float> dscale({1, 1, 1, 8, 8});
    Tensor<float> dbias({1, 1, 1, 8, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 2)));
}

TEST(TestGpuLayernormBwdRefValidation, AcceptsValidParamsNormalizeDimFour5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8, 8});
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 1, 8});
    Tensor<float> dx({2, 4, 8, 8, 8});
    Tensor<float> dscale({1, 1, 1, 1, 8});
    Tensor<float> dbias({1, 1, 1, 1, 8});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1)));
}

// --- validateConsistentDimensions() throw paths ---

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnEmptyRank)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy(std::vector<int64_t>{});
    Tensor<float> x(std::vector<int64_t>{});
    Tensor<float> scale(std::vector<int64_t>{});
    Tensor<float> dx(std::vector<int64_t>{});
    Tensor<float> dscale(std::vector<int64_t>{});
    Tensor<float> dbias(std::vector<int64_t>{});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnNormalizedDimCountOutOfRange)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 0)),
        std::invalid_argument);
    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 5)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefParity, MatchesCpuRef1DAnd2DAnd3DAnd6DAnd9D)
{
    SKIP_IF_NO_DEVICES();
    const unsigned int seed = getGlobalTestSeed();

    {
        Tensor<float> dy({16});
        Tensor<float> x({16});
        Tensor<float> scale({16});
        Tensor<float> dxCpu({16});
        Tensor<float> dxGpu({16});
        Tensor<float> dscaleCpu({16});
        Tensor<float> dscaleGpu({16});
        Tensor<float> dbiasCpu({16});
        Tensor<float> dbiasGpu({16});
        fillWithRandomValues(dy, -1.0f, 1.0f, seed);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, float, float>(dy,
                                                                          x,
                                                                          scale,
                                                                          dxCpu,
                                                                          dscaleCpu,
                                                                          dbiasCpu,
                                                                          LAYERNORM_DEFAULT_EPSILON,
                                                                          nullptr,
                                                                          nullptr,
                                                                          1);
        GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(dy,
                                                                          x,
                                                                          scale,
                                                                          dxGpu,
                                                                          dscaleGpu,
                                                                          dbiasGpu,
                                                                          LAYERNORM_DEFAULT_EPSILON,
                                                                          nullptr,
                                                                          nullptr,
                                                                          1);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }

    {
        Tensor<float> dy({4, 12});
        Tensor<float> x({4, 12});
        Tensor<float> scale({12});
        Tensor<float> dxCpu({4, 12});
        Tensor<float> dxGpu({4, 12});
        Tensor<float> dscaleCpu({12});
        Tensor<float> dscaleGpu({12});
        Tensor<float> dbiasCpu({12});
        Tensor<float> dbiasGpu({12});
        Tensor<float> mean({4});
        Tensor<float> rstd({4});
        fillWithRandomValues(dy, -1.0f, 1.0f, seed + 3);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 4);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 5);
        fillWithRandomValues(mean, -0.5f, 0.5f, seed + 6);
        fillWithRandomValues(rstd, 0.5f, 1.5f, seed + 7);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();
        mean.memory().hostData();
        rstd.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
            dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 1);
        GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
            dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 1);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }

    {
        Tensor<float> dy({2, 4, 8});
        Tensor<float> x({2, 4, 8});
        Tensor<float> scale({1, 4, 8});
        Tensor<float> dxCpu({2, 4, 8});
        Tensor<float> dxGpu({2, 4, 8});
        Tensor<float> dscaleCpu({1, 4, 8});
        Tensor<float> dscaleGpu({1, 4, 8});
        Tensor<float> dbiasCpu({1, 4, 8});
        Tensor<float> dbiasGpu({1, 4, 8});
        fillWithRandomValues(dy, -1.0f, 1.0f, seed + 8);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 9);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 10);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxCpu,
            dscaleCpu,
            dbiasCpu,
            LAYERNORM_DEFAULT_EPSILON,
            nullptr,
            nullptr,
            2);
        GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxGpu,
            dscaleGpu,
            dbiasGpu,
            LAYERNORM_DEFAULT_EPSILON,
            nullptr,
            nullptr,
            2);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }

    {
        const std::vector<int64_t> dims = {2, 2, 2, 2, 3, 4};
        const std::vector<int64_t> scaleDims = {1, 1, 2, 2, 3, 4};
        Tensor<float> dy(dims);
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> dxCpu(dims);
        Tensor<float> dxGpu(dims);
        Tensor<float> dscaleCpu(scaleDims);
        Tensor<float> dscaleGpu(scaleDims);
        Tensor<float> dbiasCpu(scaleDims);
        Tensor<float> dbiasGpu(scaleDims);
        fillWithRandomValues(dy, -1.0f, 1.0f, seed + 11);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 12);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 13);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxCpu,
            dscaleCpu,
            dbiasCpu,
            LAYERNORM_DEFAULT_EPSILON,
            nullptr,
            nullptr,
            4);
        GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxGpu,
            dscaleGpu,
            dbiasGpu,
            LAYERNORM_DEFAULT_EPSILON,
            nullptr,
            nullptr,
            4);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }

    {
        const std::vector<int64_t> dims = {2, 1, 2, 1, 2, 1, 2, 1, 3};
        const std::vector<int64_t> scaleDims = {1, 1, 1, 1, 1, 1, 1, 1, 3};
        Tensor<float> dy(dims);
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> dxCpu(dims);
        Tensor<float> dxGpu(dims);
        Tensor<float> dscaleCpu(scaleDims);
        Tensor<float> dscaleGpu(scaleDims);
        Tensor<float> dbiasCpu(scaleDims);
        Tensor<float> dbiasGpu(scaleDims);
        fillWithRandomValues(dy, -1.0f, 1.0f, seed + 14);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 15);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 16);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, float, float>(dy,
                                                                          x,
                                                                          scale,
                                                                          dxCpu,
                                                                          dscaleCpu,
                                                                          dbiasCpu,
                                                                          LAYERNORM_DEFAULT_EPSILON,
                                                                          nullptr,
                                                                          nullptr,
                                                                          1);
        GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(dy,
                                                                          x,
                                                                          scale,
                                                                          dxGpu,
                                                                          dscaleGpu,
                                                                          dbiasGpu,
                                                                          LAYERNORM_DEFAULT_EPSILON,
                                                                          nullptr,
                                                                          nullptr,
                                                                          1);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }
}

TEST(TestGpuLayernormBwdRefParity, WeightsLargeInnerExceedsOuterTimesLocalSize)
{
    SKIP_IF_NO_DEVICES();
    constexpr int64_t OUTER = 2;
    constexpr int64_t INNER = 4096;
    Tensor<float> dy({OUTER, INNER});
    Tensor<float> x({OUTER, INNER});
    Tensor<float> scale({INNER});
    Tensor<float> dxCpu({OUTER, INNER});
    Tensor<float> dxGpu({OUTER, INNER});
    Tensor<float> dscaleCpu({INNER});
    Tensor<float> dscaleGpu({INNER});
    Tensor<float> dbiasCpu({INNER});
    Tensor<float> dbiasGpu({INNER});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dy, -1.0f, 1.0f, seed);
    fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1);
    GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnScaleMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 4, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnDscaleMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 4, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnDbiasMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 4, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnOutputMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 4, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)),
        std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnMeanMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});
    Tensor<double> mean({4, 1, 1, 1});
    Tensor<double> rstd({2, 1, 1, 1});

    EXPECT_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
                     dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 3)),
                 std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnRstdMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});
    Tensor<double> mean({2, 1, 1, 1});
    Tensor<double> rstd({4, 1, 1, 1});

    EXPECT_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
                     dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 3)),
                 std::invalid_argument);
}

TEST(TestGpuLayernormBwdRefValidation, ThrowsOnNormalizedDimCountMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_THROW(
        (GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 2)),
        std::invalid_argument);
}

// --- Non-packed, permuted, and independent-stride parity tests ---

TEST(TestGpuLayernormBwdRefParity, MatchesCpuRefNonPackedAndPermutedStrides)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> affineDims = {1, 1, 4, 5};
    const std::vector<int64_t> statDims = {2, 3, 1, 1};

    const std::vector<int64_t> dyStrides = generateStrides(dims, {2, 0, 3, 1});
    const std::vector<int64_t> xStrides = {200, 50, 12, 2};
    const std::vector<int64_t> dxStrides = generateStrides(dims, TensorLayout::NHWC.strideOrder);
    const std::vector<int64_t> scaleStrides = {40, 40, 10, 2};
    const std::vector<int64_t> dscaleStrides = generateStrides(affineDims, {2, 0, 3, 1});
    const std::vector<int64_t> dbiasStrides = {40, 40, 10, 2};
    const std::vector<int64_t> meanStrides = {9, 2, 1, 1};
    const std::vector<int64_t> rstdStrides = {1, 4, 1, 1};

    Tensor<float> dy(dims, dyStrides);
    Tensor<float> x(dims, xStrides);
    Tensor<float> scale(affineDims, scaleStrides);
    Tensor<double> mean(statDims, meanStrides);
    Tensor<double> rstd(statDims, rstdStrides);
    Tensor<float> dxCpu(dims, dxStrides);
    Tensor<float> dxGpu(dims, dxStrides);
    Tensor<float> dscaleCpu(affineDims, dscaleStrides);
    Tensor<float> dscaleGpu(affineDims, dscaleStrides);
    Tensor<float> dbiasCpu(affineDims, dbiasStrides);
    Tensor<float> dbiasGpu(affineDims, dbiasStrides);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dy, -1.0f, 1.0f, seed);
    fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(mean, -0.5, 0.5, seed + 3);
    fillWithRandomValues(rstd, 0.5, 1.5, seed + 4);
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();
    mean.memory().hostData();
    rstd.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 2);
    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, LAYERNORM_DEFAULT_EPSILON, &mean, &rstd, 2);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuLayernormBwdRefParity, MatchesCpuRefSplitRanksExceedingInlineCapacity)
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
    for(size_t idx = 0; idx < cases.size(); ++idx)
    {
        const auto& tc = cases[idx];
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

        Tensor<float> dy(tc.dims, ioStrides);
        Tensor<float> x(tc.dims, ioStrides);
        Tensor<float> scale(affineDims, affineStrides);
        Tensor<double> mean(statDims, statStrides);
        Tensor<double> rstd(statDims, statStrides);
        Tensor<float> dxCpu(tc.dims, ioStrides);
        Tensor<float> dxGpu(tc.dims, ioStrides);
        Tensor<float> dscaleCpu(affineDims, affineStrides);
        Tensor<float> dscaleGpu(affineDims, affineStrides);
        Tensor<float> dbiasCpu(affineDims, affineStrides);
        Tensor<float> dbiasGpu(affineDims, affineStrides);

        fillWithRandomValues(dy, -1.0f, 1.0f, seed);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
        fillWithRandomValues(mean, -0.5, 0.5, seed + 3);
        fillWithRandomValues(rstd, 0.5, 1.5, seed + 4);
        seed += 5;
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();
        mean.memory().hostData();
        rstd.memory().hostData();

        const bool passStats = (idx % 2 == 0);
        Tensor<double>* meanPtr = passStats ? &mean : nullptr;
        Tensor<double>* rstdPtr = passStats ? &rstd : nullptr;

        CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxCpu,
            dscaleCpu,
            dbiasCpu,
            LAYERNORM_DEFAULT_EPSILON,
            meanPtr,
            rstdPtr,
            tc.normalizedDimCount);
        GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy,
            x,
            scale,
            dxGpu,
            dscaleGpu,
            dbiasGpu,
            LAYERNORM_DEFAULT_EPSILON,
            meanPtr,
            rstdPtr,
            tc.normalizedDimCount);

        assertAllClose(dxCpu, dxGpu, getTolerance<float>(), "dx");
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>(), "dscale");
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>(), "dbias");
    }
}

TEST(TestGpuLayernormBwdRefParity, MatchesCpuRefBatchExceedingMaxGrid)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t BATCH_COUNT = 65537;
    Tensor<float> dy({BATCH_COUNT, 2});
    Tensor<float> x({BATCH_COUNT, 2});
    Tensor<float> scale({1, 2});
    Tensor<float> dxCpu({BATCH_COUNT, 2});
    Tensor<float> dxGpu({BATCH_COUNT, 2});
    Tensor<float> dscaleCpu({1, 2});
    Tensor<float> dscaleGpu({1, 2});
    Tensor<float> dbiasCpu({1, 2});
    Tensor<float> dbiasGpu({1, 2});

    auto* dyHost = dy.memory().hostData();
    auto* xHost = x.memory().hostData();
    for(int64_t b = 0; b < BATCH_COUNT; ++b)
    {
        const float dyBase = static_cast<float>((b % 7) - 3) * 0.1f;
        const float xBase = static_cast<float>((b % 11) - 5) * 0.1f;
        dyHost[2 * b] = dyBase;
        dyHost[(2 * b) + 1] = -dyBase + 0.2f;
        xHost[2 * b] = xBase;
        xHost[(2 * b) + 1] = xBase + 1.0f;
    }
    dy.memory().markHostModified();
    x.memory().markHostModified();

    auto* scaleHost = scale.memory().hostData();
    scaleHost[0] = 1.25f;
    scaleHost[1] = -0.75f;
    scale.memory().markHostModified();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1);
    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 1);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, 1e-4f);
    assertAllClose(dbiasCpu, dbiasGpu, 1e-4f);
}

TEST(TestGpuLayernormBwdRefParity, LargeOffsetAndLargeExtentMatchDoubleAccumulation)
{
    SKIP_IF_NO_DEVICES();

    constexpr double EPSILON = 1e-5;

    // Large-offset small-variance case where float-only accumulation collapses variance.
    {
        Tensor<float> dy({1, 2});
        Tensor<float> x({1, 2});
        Tensor<float> scale({1, 2});
        Tensor<float> dxCpu({1, 2});
        Tensor<float> dxGpu({1, 2});
        Tensor<float> dscaleCpu({1, 2});
        Tensor<float> dscaleGpu({1, 2});
        Tensor<float> dbiasCpu({1, 2});
        Tensor<float> dbiasGpu({1, 2});

        dy.setHostValue(1.0f, 0, 0);
        dy.setHostValue(-0.5f, 0, 1);
        x.setHostValue(100000.0f, 0, 0);
        x.setHostValue(100000.0078125f, 0, 1);
        scale.fillWithValue(1.0f);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, EPSILON, nullptr, nullptr, 1);
        GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
            dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, EPSILON, nullptr, nullptr, 1);

        assertAllClose(dxCpu, dxGpu, 1e-4f, "dx");
        assertAllClose(dscaleCpu, dscaleGpu, 1e-4f, "dscale");
        assertAllClose(dbiasCpu, dbiasGpu, 1e-4f, "dbias");
    }

    // Large-extent case (> 4096) with constant large offset + small deterministic oscillation.
    {
        constexpr int64_t BATCH = 2;
        constexpr int64_t EXTENT = 16384;
        Tensor<float> dy({BATCH, EXTENT});
        Tensor<float> x({BATCH, EXTENT});
        Tensor<float> scale({1, EXTENT});
        Tensor<float> dxCpu({BATCH, EXTENT});
        Tensor<float> dxGpu({BATCH, EXTENT});
        Tensor<float> dscaleCpu({1, EXTENT});
        Tensor<float> dscaleGpu({1, EXTENT});
        Tensor<float> dbiasCpu({1, EXTENT});
        Tensor<float> dbiasGpu({1, EXTENT});

        for(int64_t r = 0; r < BATCH; ++r)
        {
            for(int64_t c = 0; c < EXTENT; ++c)
            {
                x.setHostValue(1000.0f + (((r + c) % 2 == 0) ? 0.015625f : -0.015625f), r, c);
                dy.setHostValue(((r + c) % 3 == 0) ? 1.0f : -0.5f, r, c);
            }
        }
        scale.fillWithValue(1.0f);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();

        CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
            dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, EPSILON, nullptr, nullptr, 1);
        GpuFpReferenceLayernorm::bprop<float, float, float, float, float>(
            dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, EPSILON, nullptr, nullptr, 1);

        assertAllClose(dxCpu, dxGpu, 1e-4f, "dx");
        assertAllClose(dscaleCpu, dscaleGpu, 1e-4f, "dscale");
        assertAllClose(dbiasCpu, dbiasGpu, 1e-4f, "dbias");
    }
}

// --- Mixed type tests ---

TEST(TestGpuLayernormBwdRefMixedType, FloatInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<float> dxCpu({2, 3, 4, 4});
    Tensor<float> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasCpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, HalfType, float, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxCpu,
        dscaleCpu,
        dbiasCpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    GpuFpReferenceLayernorm::bprop<float, HalfType, float, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxGpu,
        dscaleGpu,
        dbiasGpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<HalfType>());
}

TEST(TestGpuLayernormBwdRefMixedType, HalfInputFloatScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> dyTensor({2, 3, 4, 4});
    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> dxCpu({2, 3, 4, 4});
    Tensor<HalfType> dxGpu({2, 3, 4, 4});
    Tensor<float> dscaleCpu({1, 3, 4, 4});
    Tensor<float> dscaleGpu({1, 3, 4, 4});
    Tensor<float> dbiasCpu({1, 3, 4, 4});
    Tensor<float> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<HalfType, float, HalfType, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxCpu,
        dscaleCpu,
        dbiasCpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    GpuFpReferenceLayernorm::bprop<HalfType, float, HalfType, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxGpu,
        dscaleGpu,
        dbiasGpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<HalfType>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuLayernormBwdRefMixedType, HalfInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> dyTensor({2, 3, 4, 4});
    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<HalfType> dxCpu({2, 3, 4, 4});
    Tensor<HalfType> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasCpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<HalfType, HalfType, HalfType, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxCpu,
        dscaleCpu,
        dbiasCpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    GpuFpReferenceLayernorm::bprop<HalfType, HalfType, HalfType, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxGpu,
        dscaleGpu,
        dbiasGpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<HalfType>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<HalfType>());
}

TEST(TestGpuLayernormBwdRefMixedType, BfloatInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> scaleTensor({1, 3, 4, 4});
    Tensor<BFloat16Type> dxCpu({2, 3, 4, 4});
    Tensor<BFloat16Type> dxGpu({2, 3, 4, 4});
    Tensor<BFloat16Type> dscaleCpu({1, 3, 4, 4});
    Tensor<BFloat16Type> dscaleGpu({1, 3, 4, 4});
    Tensor<BFloat16Type> dbiasCpu({1, 3, 4, 4});
    Tensor<BFloat16Type> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, BFloat16Type, BFloat16Type, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxCpu,
        dscaleCpu,
        dbiasCpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    GpuFpReferenceLayernorm::bprop<float, BFloat16Type, BFloat16Type, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxGpu,
        dscaleGpu,
        dbiasGpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<BFloat16Type>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<BFloat16Type>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<BFloat16Type>());
}

TEST(TestGpuLayernormBwdRefMixedType, BfloatInputHalfScaleBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> dyTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<BFloat16Type> dxCpu({2, 3, 4, 4});
    Tensor<BFloat16Type> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasCpu({1, 3, 4, 4});
    Tensor<HalfType> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        dyTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<BFloat16Type, HalfType, BFloat16Type, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxCpu,
        dscaleCpu,
        dbiasCpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    GpuFpReferenceLayernorm::bprop<BFloat16Type, HalfType, BFloat16Type, double, double>(
        dyTensor,
        xTensor,
        scaleTensor,
        dxGpu,
        dscaleGpu,
        dbiasGpu,
        LAYERNORM_DEFAULT_EPSILON,
        nullptr,
        nullptr,
        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<BFloat16Type>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<HalfType>());
}

// --- Optional argument tests ---

TEST(TestGpuLayernormBwdRefOptionalArgs, WithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<double> meanTensor({2, 1, 1, 1});
    Tensor<double> rstdTensor({2, 1, 1, 1});
    Tensor<float> dxCpu({2, 3, 4, 4});
    Tensor<float> dxGpu({2, 3, 4, 4});
    Tensor<float> dscaleCpu({1, 3, 4, 4});
    Tensor<float> dscaleGpu({1, 3, 4, 4});
    Tensor<float> dbiasCpu({1, 3, 4, 4});
    Tensor<float> dbiasGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(
        meanTensor, static_cast<double>(-1.0f), static_cast<double>(1.0f), seed + 3);
    fillWithRandomValues(
        rstdTensor, static_cast<double>(-1.0f), static_cast<double>(1.0f), seed + 4);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    meanTensor.memory().hostData();
    rstdTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxCpu,
                                                                        dscaleCpu,
                                                                        dbiasCpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        &meanTensor,
                                                                        &rstdTensor,
                                                                        3);

    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxGpu,
                                                                        dscaleGpu,
                                                                        dbiasGpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        &meanTensor,
                                                                        &rstdTensor,
                                                                        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

// -- Channel-last layout tests ---

TEST(TestGpuLayernormBwdRefChannelLast, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dxCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dxGpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleCpu({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleGpu({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dbiasCpu({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dbiasGpu({1, 4, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxCpu,
                                                                        dscaleCpu,
                                                                        dbiasCpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        nullptr,
                                                                        nullptr,
                                                                        3);

    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxGpu,
                                                                        dscaleGpu,
                                                                        dbiasGpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        nullptr,
                                                                        nullptr,
                                                                        3);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuLayernormBwdRefChannelLast, MatchesCpuRefWithMeanAndRstd)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<double> meanTensor({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<double> rstdTensor({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<float> dxCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dxGpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleCpu({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleGpu({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dbiasCpu({1, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dbiasGpu({1, 1, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(
        meanTensor, static_cast<double>(-1.0f), static_cast<double>(1.0f), seed + 3);
    fillWithRandomValues(
        rstdTensor, static_cast<double>(-1.0f), static_cast<double>(1.0f), seed + 4);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    meanTensor.memory().hostData();
    rstdTensor.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxCpu,
                                                                        dscaleCpu,
                                                                        dbiasCpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        &meanTensor,
                                                                        &rstdTensor,
                                                                        2);

    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(dyTensor,
                                                                        xTensor,
                                                                        scaleTensor,
                                                                        dxGpu,
                                                                        dscaleGpu,
                                                                        dbiasGpu,
                                                                        LAYERNORM_DEFAULT_EPSILON,
                                                                        &meanTensor,
                                                                        &rstdTensor,
                                                                        2);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

// --- Test suite instantiations ---

using TestGpuLayernormBwdRef4DFp32 = LayernormBwdTestSuite<float, float, float, double>;
using TestGpuLayernormBwdRef4DFp16 = LayernormBwdTestSuite<HalfType, HalfType, HalfType, double>;
using TestGpuLayernormBwdRef4DBfp16
    = LayernormBwdTestSuite<BFloat16Type, BFloat16Type, BFloat16Type, double>;
using TestGpuLayernormBwdRef5DFp32 = LayernormBwdTestSuite<float, float, float, double>;
using TestGpuLayernormBwdRef5DFp16 = LayernormBwdTestSuite<HalfType, HalfType, HalfType, double>;
using TestGpuLayernormBwdRef5DBfp16
    = LayernormBwdTestSuite<BFloat16Type, BFloat16Type, BFloat16Type, double>;

TEST_P(TestGpuLayernormBwdRef4DFp32, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}
TEST_P(TestGpuLayernormBwdRef4DFp16, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}
TEST_P(TestGpuLayernormBwdRef4DBfp16, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}
TEST_P(TestGpuLayernormBwdRef5DFp32, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}
TEST_P(TestGpuLayernormBwdRef5DFp16, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}
TEST_P(TestGpuLayernormBwdRef5DBfp16, MatchesCpuRef)
{
    this->runLayernormBwdTest();
}

// ============================================================================
// 4D (NCHW/NHWC) tests
// ============================================================================

// --- Standard: fp32 small + medium shapes, reduced precision on small shapes ---

// P1 (dtype orthogonality): reduced-precision runs use the minimal dtype catalog in the standard
// tier (small shapes); fp32 runs the small catalog followed by the medium catalog.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef4DFp16,
                         ::testing::ValuesIn(getLayernormSmall4DDtypeTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef4DBfp16,
                         ::testing::ValuesIn(getLayernormSmall4DDtypeTestCases()));

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef4DFp32,
                         ::testing::ValuesIn(concatCases(getLayernormSmall4DTestCases(),
                                                         getLayernormMedium4DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormBwdRef4DFp32,
                         ::testing::ValuesIn(getLayernormLarge4DTestCases()));

// ============================================================================
// 5D (NCDHW/NDHWC) shape tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuLayernormBwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormSmall5DTestCases()));

// P1 (dtype orthogonality): reduced-precision runs use the minimal dtype catalog in the standard
// tier (small shapes); fp32 runs the small (StandardSmall) and medium (Standard) catalogs.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef5DFp16,
                         ::testing::ValuesIn(getLayernormSmall5DDtypeTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef5DBfp16,
                         ::testing::ValuesIn(getLayernormSmall5DDtypeTestCases()));

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuLayernormBwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormMedium5DTestCases()));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuLayernormBwdRef5DFp32,
                         ::testing::ValuesIn(getLayernormLarge5DTestCases()));

// ============================================================================
// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*TestGpuLayernormBwdRefEdgeCaseValidation* flags.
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

TEST(TestGpuLayernormBwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxOuterSizeForCurrentDevice() - 1;
    Tensor<float> dy({outerSize, 1, 1, 1});
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> dx({outerSize, 1, 1, 1});
    Tensor<float> dscale({1, 1, 1, 1});
    Tensor<float> dbias({1, 1, 1, 1});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)));
}

TEST(TestGpuLayernormBwdRefEdgeCaseValidation, DISABLED_OuterSizeAtMaxBlocksSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxOuterSizeForCurrentDevice();
    Tensor<float> dy({outerSize, 1, 1, 1});
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<float> dx({outerSize, 1, 1, 1});
    Tensor<float> dscale({1, 1, 1, 1});
    Tensor<float> dbias({1, 1, 1, 1});

    EXPECT_NO_THROW((GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dx, dscale, dbias, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3)));
}

TEST(TestGpuLayernormBwdRefEdgeCaseValidation, DISABLED_BeyondInt32InnerSizeIfMemoryAllows)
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

    Tensor<float> dy({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> x({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> scale({1, 1, 1, INNER_SIZE});
    Tensor<float> dxCpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> dxGpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> dscaleCpu({1, 1, 1, INNER_SIZE});
    Tensor<float> dscaleGpu({1, 1, 1, INNER_SIZE});
    Tensor<float> dbiasCpu({1, 1, 1, INNER_SIZE});
    Tensor<float> dbiasGpu({1, 1, 1, INNER_SIZE});

    // Calculate the required memory for input, scale, and output tensors
    const size_t requiredBytes
        = (dy.elementCount() + x.elementCount() + scale.elementCount() + dxGpu.elementCount()
           + dscaleGpu.elementCount() + dbiasGpu.elementCount())
          * sizeof(float);
    if(requiredBytes > freeBytes)
    {
        GTEST_SKIP() << "Insufficient GPU memory for the test. Required: " << requiredBytes
                     << " bytes, Free: " << freeBytes << " bytes.";
    }

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dy, -1.0f, 1.0f, seed);
    fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();

    CpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3);
    GpuFpReferenceLayernorm::bprop<float, float, float, double, double>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, LAYERNORM_DEFAULT_EPSILON, nullptr, nullptr, 3);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

using TestGpuLayernormBwdRefEdgeCaseValidationFp32
    = LayernormBwdTestSuite<float, float, float, double>;

TEST_P(TestGpuLayernormBwdRefEdgeCaseValidationFp32, DISABLED_MatchesCpuRef)
{
    this->runLayernormBwdTest();
}

INSTANTIATE_TEST_SUITE_P(SkinnyModerate,
                         TestGpuLayernormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormSkinnyModerateTestCases()));

INSTANTIATE_TEST_SUITE_P(PowerOfTwo,
                         TestGpuLayernormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormPowerOfTwoTestCases()));

INSTANTIATE_TEST_SUITE_P(
    SkinnyInt32Scale, TestGpuLayernormBwdRefEdgeCaseValidationFp32, ::testing::ValuesIn([]() {
        return getLayernormSkinnyInt32ScaleTestCases(getMaxOuterSizeForCurrentDevice());
    }()));

INSTANTIATE_TEST_SUITE_P(InnerSizeInt32Boundary,
                         TestGpuLayernormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getLayernormInnerSizeInt32BoundaryTestCases()));
