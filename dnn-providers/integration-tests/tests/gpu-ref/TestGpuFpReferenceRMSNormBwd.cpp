// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRMSNormBwdRefTestFixture.hpp"
#include "QuickCases.hpp"

// --- Valid configurations ---

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::rmsnorm;
using namespace hipdnn_gpu_ref;
using namespace gpu_rmsnorm_ref_test;
using namespace gpu_rmsnorm_bwd_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParams3D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8});
    Tensor<float> x({2, 4, 8});
    Tensor<float> scale({1, 4, 8});
    Tensor<double> invRms({2, 1, 1});
    Tensor<float> dx({2, 4, 8});
    Tensor<float> dscale({1, 4, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParams4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParams5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8, 8});
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 4, 8, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scale({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<double> invRms({2, 1, 1, 1}, TensorLayout::NHWC);
    Tensor<float> dx({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscale({1, 4, 8, 8}, TensorLayout::NHWC);

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParamsWithBias)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 4, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale, &dbias));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParamsNormalizeDimTwo4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 8, 8});
    Tensor<double> invRms({2, 4, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 1, 8, 8});
    Tensor<float> dbias({1, 1, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale, &dbias));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParamsNormalizeDimThree4D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 1, 1, 8});
    Tensor<double> invRms({2, 4, 8, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 1, 1, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefValidation, AcceptsValidParamsNormalizeDimThree5D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8, 8});
    Tensor<float> x({2, 4, 8, 8, 8});
    Tensor<float> scale({1, 1, 1, 8, 8});
    Tensor<double> invRms({2, 4, 8, 1, 1});
    Tensor<float> dx({2, 4, 8, 8, 8});
    Tensor<float> dscale({1, 1, 1, 8, 8});
    Tensor<float> dbias({1, 1, 1, 8, 8});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale, &dbias));
}

// --- validateConsistentDimensions() throw paths ---

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnInputRankTooSmall)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({8});
    Tensor<float> x({8});
    Tensor<float> scale({8});
    Tensor<double> invRms({1});
    Tensor<float> dx({8});
    Tensor<float> dscale({8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefParity, MatchesCpuRef2D)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({4, 16});
    Tensor<float> x({4, 16});
    Tensor<float> scale({1, 16});
    Tensor<double> invRms({4, 1});
    Tensor<float> dxCpu({4, 16});
    Tensor<float> dxGpu({4, 16});
    Tensor<float> dscaleCpu({1, 16});
    Tensor<float> dscaleGpu({1, 16});
    Tensor<float> dbiasCpu({1, 16});
    Tensor<float> dbiasGpu({1, 16});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dy, -1.0f, 1.0f, seed);
    fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(invRms, 0.2, 2.0, seed + 3);
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();
    invRms.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(dy, x, scale, invRms, dxCpu, dscaleCpu, &dbiasCpu);
    GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dxGpu, dscaleGpu, &dbiasGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnScaleRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({4, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnGradOutputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnGradInputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnInvRmsRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnDscaleRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({4, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnDbiasRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({4, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale, &dbias),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnInputGradOutputShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 4});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnInputGradInputShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 4});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnScaleDscaleShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 1, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnScaleDbiasShapeMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});
    Tensor<float> dbias({1, 1, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale, &dbias),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnAffineLeadingDimsNotOne)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({2, 4, 8, 8});
    Tensor<double> invRms({2, 1, 1, 1});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({2, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnNullOperandDims)
{
    const std::vector<int64_t> ioDims{2, 4, 8, 8};
    const std::vector<int64_t> ioStrides{256, 64, 8, 1};
    const std::vector<int64_t> scaleDims{1, 4, 8, 8};
    const std::vector<int64_t> scaleStrides{256, 64, 8, 1};
    const std::vector<int64_t> invRmsDims{2, 1, 1, 1};
    const std::vector<int64_t> invRmsStrides{1, 1, 1, 1};

    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using Operand = GpuFpReferenceRMSNorm::Operand;

    const Operand validIo{DataType::FLOAT, nullptr, &ioDims, &ioStrides};
    const Operand validScale{DataType::FLOAT, nullptr, &scaleDims, &scaleStrides};
    const Operand validInvRms{DataType::DOUBLE, nullptr, &invRmsDims, &invRmsStrides};
    const Operand nullDimsIo{DataType::FLOAT, nullptr, nullptr, &ioStrides};
    const Operand nullDimsScale{DataType::FLOAT, nullptr, nullptr, &scaleStrides};
    const Operand nullDimsInvRms{DataType::DOUBLE, nullptr, nullptr, &invRmsStrides};

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(validIo,
                                              validIo,
                                              validScale,
                                              validInvRms,
                                              nullDimsIo,
                                              validScale,
                                              nullptr,
                                              DataType::DOUBLE),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(nullDimsIo,
                                              validIo,
                                              validScale,
                                              validInvRms,
                                              validIo,
                                              validScale,
                                              nullptr,
                                              DataType::DOUBLE),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(validIo,
                                              validIo,
                                              nullDimsScale,
                                              validInvRms,
                                              validIo,
                                              validScale,
                                              nullptr,
                                              DataType::DOUBLE),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(validIo,
                                              validIo,
                                              validScale,
                                              validInvRms,
                                              validIo,
                                              nullDimsScale,
                                              nullptr,
                                              DataType::DOUBLE),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(validIo,
                                              validIo,
                                              validScale,
                                              validInvRms,
                                              validIo,
                                              validScale,
                                              &nullDimsScale,
                                              DataType::DOUBLE),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop(validIo,
                                              validIo,
                                              validScale,
                                              nullDimsInvRms,
                                              validIo,
                                              validScale,
                                              nullptr,
                                              DataType::DOUBLE),
                 std::invalid_argument);
}

TEST(TestGpuRMSNormBwdRefValidation, ThrowsOnInvRmsDimsNotDerivedFromInputAndScale)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 4, 8, 8});
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 8, 8});
    Tensor<double> invRms({2, 1, 8, 8});
    Tensor<float> dx({2, 4, 8, 8});
    Tensor<float> dscale({1, 4, 8, 8});

    EXPECT_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale),
                 std::invalid_argument);
}

// --- High-rank and non-packed/permuted stride parity tests ---

TEST(TestGpuRMSNormBwdRefParity, MatchesCpuRef6DAnd9D)
{
    SKIP_IF_NO_DEVICES();
    const unsigned int seed = getGlobalTestSeed();

    {
        const std::vector<int64_t> dims = {2, 2, 2, 2, 3, 4};
        const std::vector<int64_t> scaleDims = {1, 1, 2, 2, 3, 4};
        const std::vector<int64_t> invRmsDims = {2, 2, 1, 1, 1, 1};
        Tensor<float> dy(dims);
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<double> invRms(invRmsDims);
        Tensor<float> dxCpu(dims);
        Tensor<float> dxGpu(dims);
        Tensor<float> dscaleCpu(scaleDims);
        Tensor<float> dscaleGpu(scaleDims);
        Tensor<float> dbiasCpu(scaleDims);
        Tensor<float> dbiasGpu(scaleDims);
        fillWithRandomValues(dy, -1.0f, 1.0f, seed);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
        fillWithRandomValues(invRms, 0.2, 2.0, seed + 3);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();
        invRms.memory().hostData();

        CpuFpReferenceRMSNorm::backward<float>(dy, x, scale, invRms, dxCpu, dscaleCpu, &dbiasCpu);
        GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dxGpu, dscaleGpu, &dbiasGpu);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }

    {
        const std::vector<int64_t> dims = {2, 1, 2, 1, 2, 1, 2, 1, 3};
        const std::vector<int64_t> scaleDims = {1, 1, 1, 1, 1, 1, 1, 1, 3};
        const std::vector<int64_t> invRmsDims = {2, 1, 2, 1, 2, 1, 2, 1, 1};
        Tensor<float> dy(dims);
        Tensor<float> x(dims);
        Tensor<float> scale(scaleDims);
        Tensor<float> invRms(invRmsDims);
        Tensor<float> dxCpu(dims);
        Tensor<float> dxGpu(dims);
        Tensor<float> dscaleCpu(scaleDims);
        Tensor<float> dscaleGpu(scaleDims);
        fillWithRandomValues(dy, -1.0f, 1.0f, seed + 4);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 5);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 6);
        fillWithRandomValues(invRms, 0.2f, 2.0f, seed + 7);
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();
        invRms.memory().hostData();

        CpuFpReferenceRMSNorm::backward<float, float, float, float, float>(
            dy, x, scale, invRms, dxCpu, dscaleCpu);
        GpuFpReferenceRMSNorm::bprop<float, float, float, float, float>(
            dy, x, scale, invRms, dxGpu, dscaleGpu);
        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    }
}

TEST(TestGpuRMSNormBwdRefParity, MatchesCpuRefNonPackedAndPermutedStrides)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const std::vector<int64_t> scaleDims = {1, 1, 4, 5};
    const std::vector<int64_t> invRmsDims = {2, 3, 1, 1};

    const std::vector<int64_t> dyStrides = generateStrides(dims, {2, 0, 3, 1});
    const std::vector<int64_t> xStrides = {200, 50, 12, 2};
    const std::vector<int64_t> dxStrides = generateStrides(dims, TensorLayout::NHWC.strideOrder);
    const std::vector<int64_t> scaleStrides = {40, 40, 10, 2};
    const std::vector<int64_t> dscaleStrides = generateStrides(scaleDims, {2, 0, 3, 1});
    const std::vector<int64_t> dbiasStrides = {40, 40, 10, 2};
    const std::vector<int64_t> invRmsStrides = {9, 2, 1, 1};

    Tensor<float> dy(dims, dyStrides);
    Tensor<float> x(dims, xStrides);
    Tensor<float> scale(scaleDims, scaleStrides);
    Tensor<double> invRms(invRmsDims, invRmsStrides);
    Tensor<float> dxCpu(dims, dxStrides);
    Tensor<float> dxGpu(dims, dxStrides);
    Tensor<float> dscaleCpu(scaleDims, dscaleStrides);
    Tensor<float> dscaleGpu(scaleDims, dscaleStrides);
    Tensor<float> dbiasCpu(scaleDims, dbiasStrides);
    Tensor<float> dbiasGpu(scaleDims, dbiasStrides);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dy, -1.0f, 1.0f, seed);
    fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(invRms, 0.2, 2.0, seed + 3);
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();
    invRms.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(dy, x, scale, invRms, dxCpu, dscaleCpu, &dbiasCpu);
    GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dxGpu, dscaleGpu, &dbiasGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormBwdRefParity, MatchesCpuRefBatchExceedingMaxGrid)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t LEAD_COUNT = 65537;
    Tensor<float> dy({LEAD_COUNT, 2});
    Tensor<float> x({LEAD_COUNT, 2});
    Tensor<float> scale({1, 2});
    Tensor<double> invRms({LEAD_COUNT, 1});
    Tensor<float> dxCpu({LEAD_COUNT, 2});
    Tensor<float> dxGpu({LEAD_COUNT, 2});
    Tensor<float> dscaleCpu({1, 2});
    Tensor<float> dscaleGpu({1, 2});

    auto* dyHost = dy.memory().hostData();
    auto* xHost = x.memory().hostData();
    auto* invRmsHost = invRms.memory().hostData();
    for(int64_t b = 0; b < LEAD_COUNT; ++b)
    {
        const float dyBase = static_cast<float>((b % 7) - 3) * 0.1f;
        const float xBase = static_cast<float>((b % 11) - 5) * 0.1f;
        dyHost[2 * b] = dyBase;
        dyHost[(2 * b) + 1] = -dyBase + 0.2f;
        xHost[2 * b] = xBase;
        xHost[(2 * b) + 1] = xBase + 1.0f;
        invRmsHost[b] = 0.5 + (static_cast<double>(b % 9) * 0.1);
    }
    dy.memory().markHostModified();
    x.memory().markHostModified();
    invRms.memory().markHostModified();

    auto* scaleHost = scale.memory().hostData();
    scaleHost[0] = 1.25f;
    scaleHost[1] = -0.75f;
    scale.memory().markHostModified();

    CpuFpReferenceRMSNorm::backward<float, float, float, float, double>(
        dy, x, scale, invRms, dxCpu, dscaleCpu);
    GpuFpReferenceRMSNorm::bprop<float, float, float, float, double>(
        dy, x, scale, invRms, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, 1e-4f);
}

TEST(TestGpuRMSNormBwdRefParity, MatchesCpuRefSplitRanksExceedingInlineCapacity)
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

        Tensor<float> dy(tc.dims, ioStrides);
        Tensor<float> x(tc.dims, ioStrides);
        Tensor<float> scale(scaleDims, scaleStrides);
        Tensor<double> invRms(invRmsDims, invRmsStrides);
        Tensor<float> dxCpu(tc.dims, ioStrides);
        Tensor<float> dxGpu(tc.dims, ioStrides);
        Tensor<float> dscaleCpu(scaleDims, scaleStrides);
        Tensor<float> dscaleGpu(scaleDims, scaleStrides);
        Tensor<float> dbiasCpu(scaleDims, scaleStrides);
        Tensor<float> dbiasGpu(scaleDims, scaleStrides);

        fillWithRandomValues(dy, -1.0f, 1.0f, seed);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
        fillWithRandomValues(scale, -1.0f, 1.0f, seed + 2);
        fillWithRandomValues(invRms, 0.2, 2.0, seed + 3);
        seed += 4;
        dy.memory().hostData();
        x.memory().hostData();
        scale.memory().hostData();
        invRms.memory().hostData();

        CpuFpReferenceRMSNorm::backward<float>(dy, x, scale, invRms, dxCpu, dscaleCpu, &dbiasCpu);
        GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dxGpu, dscaleGpu, &dbiasGpu);

        assertAllClose(dxCpu, dxGpu, getTolerance<float>());
        assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
        assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
    }
}

// --- Mixed type tests ---

TEST(TestGpuRMSNormBwdRefMixedType, FloatInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<float> dxCpu({2, 3, 4, 4});
    Tensor<float> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float, float, HalfType, float, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);

    GpuFpReferenceRMSNorm::bprop<float, float, HalfType, float, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
}

TEST(TestGpuRMSNormBwdRefMixedType, HalfInputFloatScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> dyTensor({2, 3, 4, 4});
    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<HalfType> dxCpu({2, 3, 4, 4});
    Tensor<HalfType> dxGpu({2, 3, 4, 4});
    Tensor<float> dscaleCpu({1, 3, 4, 4});
    Tensor<float> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<HalfType, HalfType, float, HalfType, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);

    GpuFpReferenceRMSNorm::bprop<HalfType, HalfType, float, HalfType, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<HalfType>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormBwdRefMixedType, HalfInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> dyTensor({2, 3, 4, 4});
    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<HalfType> dxCpu({2, 3, 4, 4});
    Tensor<HalfType> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<HalfType>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);
    GpuFpReferenceRMSNorm::bprop<HalfType>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<HalfType>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
}

TEST(TestGpuRMSNormBwdRefMixedType, BfloatInputFloatGradInput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> dyTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<float> dxCpu({2, 3, 4, 4});
    Tensor<float> dxGpu({2, 3, 4, 4});
    Tensor<BFloat16Type> dscaleCpu({1, 3, 4, 4});
    Tensor<BFloat16Type> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        dyTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<BFloat16Type, BFloat16Type, BFloat16Type, float, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);

    GpuFpReferenceRMSNorm::bprop<BFloat16Type, BFloat16Type, BFloat16Type, float, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<BFloat16Type>());
}

TEST(TestGpuRMSNormBwdRefMixedType, BfloatInputHalfScale)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> dyTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<HalfType> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<BFloat16Type> dxCpu({2, 3, 4, 4});
    Tensor<BFloat16Type> dxGpu({2, 3, 4, 4});
    Tensor<HalfType> dscaleCpu({1, 3, 4, 4});
    Tensor<HalfType> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        dyTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<BFloat16Type, BFloat16Type, HalfType, BFloat16Type, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);
    GpuFpReferenceRMSNorm::bprop<BFloat16Type, BFloat16Type, HalfType, BFloat16Type, double>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<BFloat16Type>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<HalfType>());
}

// --- Optional argument tests ---

TEST(TestGpuRMSNormBwdRefOptionalArgs, WithBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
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
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu, &dbiasCpu);
    GpuFpReferenceRMSNorm::bprop<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu, &dbiasGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormBwdRefOptionalArgs, WithoutBias)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dyTensor({2, 3, 4, 4});
    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> scaleTensor({1, 3, 4, 4});
    Tensor<double> invRmsTensor({2, 1, 1, 1});
    Tensor<float> dxCpu({2, 3, 4, 4});
    Tensor<float> dxGpu({2, 3, 4, 4});
    Tensor<float> dscaleCpu({1, 3, 4, 4});
    Tensor<float> dscaleGpu({1, 3, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);
    GpuFpReferenceRMSNorm::bprop<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
}

// -- Channel-last layout tests ---

TEST(TestGpuRMSNormBwdRefChannelLast, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dyTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<double> invRmsTensor({2, 1, 1, 1}, TensorLayout::NHWC);
    Tensor<float> dxCpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dxGpu({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleCpu({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> dscaleGpu({1, 4, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, seed);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed + 2);
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu);
    GpuFpReferenceRMSNorm::bprop<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
}

TEST(TestGpuRMSNormBwdRefChannelLast, MatchesCpuRefWithBias)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dyTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scaleTensor({1, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<double> invRmsTensor({2, 1, 1, 1}, TensorLayout::NHWC);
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
    fillWithRandomValues(invRmsTensor, 0.1, 2.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxCpu, dscaleCpu, &dbiasCpu);
    GpuFpReferenceRMSNorm::bprop<float>(
        dyTensor, xTensor, scaleTensor, invRmsTensor, dxGpu, dscaleGpu, &dbiasGpu);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getTolerance<float>());
}

// --- Test suite instantiations ---

using TestGpuRMSNormBwdRef4DFp32 = RMSNormBwdShapeSuite<float>;
using TestGpuRMSNormBwdRef4DFp16 = RMSNormBwdShapeSuite<HalfType>;
using TestGpuRMSNormBwdRef4DBfp16 = RMSNormBwdShapeSuite<BFloat16Type>;
using TestGpuRMSNormBwdRef5DFp32 = RMSNormBwdShapeSuite<float>;
using TestGpuRMSNormBwdRef5DFp16 = RMSNormBwdShapeSuite<HalfType>;
using TestGpuRMSNormBwdRef5DBfp16 = RMSNormBwdShapeSuite<BFloat16Type>;

TEST_P(TestGpuRMSNormBwdRef4DFp32, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}
TEST_P(TestGpuRMSNormBwdRef4DFp16, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}
TEST_P(TestGpuRMSNormBwdRef4DBfp16, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}
TEST_P(TestGpuRMSNormBwdRef5DFp32, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}
TEST_P(TestGpuRMSNormBwdRef5DFp16, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}
TEST_P(TestGpuRMSNormBwdRef5DBfp16, MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}

// ============================================================================
// 4D (NCHW/NHWC) tests
// ============================================================================

// --- Standard: fp32 small + medium shapes, reduced precision on small shapes ---

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef4DFp16,
                         ::testing::ValuesIn(getRMSnormSmall4DTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef4DBfp16,
                         ::testing::ValuesIn(getRMSnormSmall4DTestCases()));

// P1 (dtype orthogonality): fp32 runs the small catalog followed by the medium catalog; reduced
// precision is covered by the small-shape run.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef4DFp32,
                         ::testing::ValuesIn(concatCases(getRMSnormSmall4DTestCases(),
                                                         getRMSnormMedium4DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormBwdRef4DFp32,
                         ::testing::ValuesIn(getRMSnormLarge4DTestCases()));

// ============================================================================
// 5D (NCDHW/NDHWC) shape tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuRMSNormBwdRef5DFp32,
                         ::testing::ValuesIn(quickCase(getRMSnormSmall5DTestCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef5DFp16,
                         ::testing::ValuesIn(getRMSnormSmall5DTestCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef5DBfp16,
                         ::testing::ValuesIn(getRMSnormSmall5DTestCases()));

// P1 (dtype orthogonality): fp32 runs the small catalog followed by the medium catalog; reduced
// precision is covered by the small-shape run.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuRMSNormBwdRef5DFp32,
                         ::testing::ValuesIn(concatCases(getRMSnormSmall5DTestCases(),
                                                         getRMSnormMedium5DTestCases())));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuRMSNormBwdRef5DFp32,
                         ::testing::ValuesIn(getRMSnormLarge5DTestCases()));

// ============================================================================
// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*TestGpuRMSNormBwdRefEdgeCaseValidation* flags.
// ============================================================================

// Dgrad: grid dim = outerSize * stride. Using stride = 1 (NCHW)
// so outerSize alone determines the grid dim.

TEST(TestGpuRMSNormBwdRefEdgeCaseValidation, DISABLED_DgradOuterSizeAtMaxBlocksMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize
        = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>() - 1;

    Tensor<float> dy({outerSize, 1, 1, 1});
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<double> invRms({outerSize, 1, 1, 1});
    Tensor<float> dx({outerSize, 1, 1, 1});
    Tensor<float> dscale({1, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefEdgeCaseValidation, DISABLED_DgradOuterSizeAtMaxBlocksSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t outerSize = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>();

    Tensor<float> dy({outerSize, 1, 1, 1});
    Tensor<float> x({outerSize, 1, 1, 1});
    Tensor<float> scale({1, 1, 1, 1});
    Tensor<double> invRms({outerSize, 1, 1, 1});
    Tensor<float> dx({outerSize, 1, 1, 1});
    Tensor<float> dscale({1, 1, 1, 1});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

// Wgrad: grid dim = ceil(innerSize / BLOCK_SIZE). Picking innerSize
// such that ceil(innerSize / BLOCK_SIZE) = maxGridSize.

namespace
{

int64_t getInnerSizeForWgrad(int64_t numBlocks)
{
    return numBlocks * static_cast<int64_t>(GpuFpReferenceRMSNorm::BLOCK_SIZE);
}

} // namespace

TEST(TestGpuRMSNormBwdRefEdgeCaseValidation, DISABLED_WgradInnerSizeAtMaxBlocksMinusOneSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t numBlocks
        = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>() - 1;
    const int64_t innerSize = getInnerSizeForWgrad(numBlocks);

    Tensor<float> dy({1, 1, 1, innerSize});
    Tensor<float> x({1, 1, 1, innerSize});
    Tensor<float> scale({1, 1, 1, innerSize});
    Tensor<double> invRms({1, 1, 1, 1});
    Tensor<float> dx({1, 1, 1, innerSize});
    Tensor<float> dscale({1, 1, 1, innerSize});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefEdgeCaseValidation, DISABLED_WgradInnerSizeAtMaxBlocksSucceeds)
{
    SKIP_IF_NO_DEVICES();
    const int64_t numBlocks = getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>();
    const int64_t innerSize = getInnerSizeForWgrad(numBlocks);

    Tensor<float> dy({1, 1, 1, innerSize});
    Tensor<float> x({1, 1, 1, innerSize});
    Tensor<float> scale({1, 1, 1, innerSize});
    Tensor<double> invRms({1, 1, 1, 1});
    Tensor<float> dx({1, 1, 1, innerSize});
    Tensor<float> dscale({1, 1, 1, innerSize});

    EXPECT_NO_THROW(GpuFpReferenceRMSNorm::bprop<float>(dy, x, scale, invRms, dx, dscale));
}

TEST(TestGpuRMSNormBwdRefEdgeCaseValidation, DISABLED_BeyondInt32InnerSizeIfMemoryAllows)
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
    Tensor<double> invRms({OUTER_SIZE, 1, 1, 1});
    Tensor<float> dxCpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> dxGpu({OUTER_SIZE, 1, 1, INNER_SIZE});
    Tensor<float> dscaleCpu({1, 1, 1, INNER_SIZE});
    Tensor<float> dscaleGpu({1, 1, 1, INNER_SIZE});

    const size_t requiredBytes
        = (dy.elementCount() + x.elementCount() + scale.elementCount() + dxCpu.elementCount()
           + dxGpu.elementCount() + dscaleCpu.elementCount() + dscaleGpu.elementCount())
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
    fillWithRandomValues(invRms, 1e-5, 1.0, seed + 3);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();
    invRms.memory().hostData();

    CpuFpReferenceRMSNorm::backward<float, float, float, float, double>(
        dy, x, scale, invRms, dxCpu, dscaleCpu, nullptr);
    GpuFpReferenceRMSNorm::bprop<float, float, float, float, double>(
        dy, x, scale, invRms, dxGpu, dscaleGpu, nullptr);

    assertAllClose(dxCpu, dxGpu, getTolerance<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getTolerance<float>());
}

using TestGpuRMSNormBwdRefEdgeCaseValidationFp32 = RMSNormBwdShapeSuite<float>;

TEST_P(TestGpuRMSNormBwdRefEdgeCaseValidationFp32, DISABLED_MatchesCpuRef)
{
    this->runRMSNormBwdShapeTest();
}

INSTANTIATE_TEST_SUITE_P(SkinnyModerate,
                         TestGpuRMSNormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormSkinnyModerateTestCases()));

INSTANTIATE_TEST_SUITE_P(PowerOfTwo,
                         TestGpuRMSNormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormPowerOfTwoTestCases()));

INSTANTIATE_TEST_SUITE_P(
    SkinnyInt32Scale, TestGpuRMSNormBwdRefEdgeCaseValidationFp32, ::testing::ValuesIn([]() {
        return getRMSnormSkinnyInt32ScaleTestCases(
            getMaxGridSizeForCurrentDevice<GpuFpReferenceRMSNorm::BLOCK_SIZE>());
    }()));

INSTANTIATE_TEST_SUITE_P(InnerSizeInt32Boundary,
                         TestGpuRMSNormBwdRefEdgeCaseValidationFp32,
                         ::testing::ValuesIn(getRMSnormInnerSizeInt32BoundaryTestCases()));
