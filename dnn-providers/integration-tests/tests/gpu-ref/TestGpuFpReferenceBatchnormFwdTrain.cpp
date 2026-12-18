// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuBatchnormFwdTrainRefTestFixture.hpp"
#include "QuickCases.hpp"
#include <cmath>
#include <limits>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::batchnorm;
using namespace hipdnn_gpu_ref;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;
using namespace gpu_batchnorm_ref_test;
using namespace gpu_batchnorm_fwd_train_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// --- Valid configurations ---

TEST(TestGpuBatchnormFwdTrainRefValidation, AcceptsValidParamsAllDims)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x3D({2, 4, 8});
    Tensor<float> scale3D({1, 4, 1});
    Tensor<float> bias3D({1, 4, 1});
    Tensor<float> y3D({2, 4, 8});
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x3D, scale3D, bias3D, y3D, 1.0e-5, 0.1));

    Tensor<float> x4D({2, 4, 8, 8});
    Tensor<float> scale4D({1, 4, 1, 1});
    Tensor<float> bias4D({1, 4, 1, 1});
    Tensor<float> y4D({2, 4, 8, 8});
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x4D, scale4D, bias4D, y4D, 1.0e-5, 0.1));

    Tensor<float> x5D({2, 4, 8, 8, 8});
    Tensor<float> scale5D({1, 4, 1, 1, 1});
    Tensor<float> bias5D({1, 4, 1, 1, 1});
    Tensor<float> y5D({2, 4, 8, 8, 8});
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x5D, scale5D, bias5D, y5D, 1.0e-5, 0.1));
}

TEST(TestGpuBatchnormFwdTrainRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x3D({2, 4, 8}, TensorLayout::NLC);
    Tensor<float> scale3D({1, 4, 1}, TensorLayout::NLC);
    Tensor<float> bias3D({1, 4, 1}, TensorLayout::NLC);
    Tensor<float> y3D({2, 4, 8}, TensorLayout::NLC);
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x3D, scale3D, bias3D, y3D, 1.0e-5, 0.1));

    Tensor<float> x4D({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> scale4D({1, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<float> bias4D({1, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<float> y4D({2, 4, 8, 8}, TensorLayout::NHWC);
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x4D, scale4D, bias4D, y4D, 1.0e-5, 0.1));

    Tensor<float> x5D({2, 4, 8, 8, 8}, TensorLayout::NDHWC);
    Tensor<float> scale5D({1, 4, 1, 1, 1}, TensorLayout::NDHWC);
    Tensor<float> bias5D({1, 4, 1, 1, 1}, TensorLayout::NDHWC);
    Tensor<float> y5D({2, 4, 8, 8, 8}, TensorLayout::NDHWC);
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::fwdTraining(x5D, scale5D, bias5D, y5D, 1.0e-5, 0.1));
}

TEST(TestGpuBatchnormFwdTrainRefValidation, AcceptsValidParamsWithSaveAndRunningStats)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> scale({1, 4, 1, 1});
    Tensor<float> bias({1, 4, 1, 1});
    Tensor<float> y({2, 4, 8, 8});
    Tensor<float> mean({1, 4, 1, 1});
    Tensor<float> invVar({1, 4, 1, 1});
    Tensor<float> prevRunningMean({1, 4, 1, 1});
    Tensor<float> prevRunningVar({1, 4, 1, 1});
    Tensor<float> nextRunningMean({1, 4, 1, 1});
    Tensor<float> nextRunningVar({1, 4, 1, 1});

    // With save stats
    EXPECT_NO_THROW(
        GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1, &mean, &invVar));

    // With running stats
    EXPECT_NO_THROW(
        (GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                                 scale,
                                                                                 bias,
                                                                                 y,
                                                                                 1.0e-5,
                                                                                 0.1,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 &prevRunningMean,
                                                                                 &prevRunningVar,
                                                                                 &nextRunningMean,
                                                                                 &nextRunningVar)));

    // With save and running stats
    EXPECT_NO_THROW((GpuFpReferenceBatchnorm::fwdTraining(x,
                                                          scale,
                                                          bias,
                                                          y,
                                                          1.0e-5,
                                                          0.1,
                                                          &mean,
                                                          &invVar,
                                                          &prevRunningMean,
                                                          &prevRunningVar,
                                                          &nextRunningMean,
                                                          &nextRunningVar)));
}

TEST(TestGpuBatchnormFwdTrainRefValidation, AcceptsAffineBroadcast)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 1, 1, 1});
    Tensor<float> bias({1, 8, 1, 1});
    Tensor<float> mean({1, 8, 1});
    Tensor<float> invVar({1, 8});

    EXPECT_NO_THROW(
        GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1, &mean, &invVar));
}

// --- Invalid configurations ---

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnInputRankTooSmall)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({4, 8});
    Tensor<float> y({4, 8});
    Tensor<float> scale({1, 8});
    Tensor<float> bias({1, 8});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnInputRankTooLarge)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({4, 8, 2, 2, 2, 2});
    Tensor<float> y({4, 8, 2, 2, 2, 2});
    Tensor<float> scale({1, 8, 1, 1, 1, 1});
    Tensor<float> bias({1, 8, 1, 1, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnOutputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2});
    Tensor<float> scale({1, 8, 1, 1});
    Tensor<float> bias({1, 8, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnAffineRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 2});
    Tensor<float> bias({1, 8, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnAffineNotChannelOnly)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 2, 1});
    Tensor<float> bias({1, 8, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnAffineWrongChannel)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 1, 1});
    Tensor<float> bias({1, 8, 1, 1});
    Tensor<float> mean({1, 4, 1, 1});
    Tensor<float> invVar({1, 8, 1, 1});

    EXPECT_THROW(
        GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1, &mean, &invVar),
        std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnInconsistentLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2}, TensorLayout::NHWC);
    Tensor<float> y({4, 8, 2, 2}, TensorLayout::NCHW);
    Tensor<float> scale({1, 8}, TensorLayout::NHWC);
    Tensor<float> bias({1, 8}, TensorLayout::NHWC);
    Tensor<float> prevRunningMean({1, 8}, TensorLayout::NHWC);
    Tensor<float> prevRunningVar({1, 8}, TensorLayout::NHWC);
    Tensor<float> nextRunningMean({1, 8}, TensorLayout::NHWC);
    Tensor<float> nextRunningVar({1, 8}, TensorLayout::NHWC);

    EXPECT_THROW(
        (GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                                 scale,
                                                                                 bias,
                                                                                 y,
                                                                                 1.0e-5,
                                                                                 0.1,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 &prevRunningMean,
                                                                                 &prevRunningVar,
                                                                                 &nextRunningMean,
                                                                                 &nextRunningVar)),
        std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnInvalidLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2}, TensorLayout::BSHD);
    Tensor<float> y({4, 8, 2, 2}, TensorLayout::BSHD);
    Tensor<float> scale({1, 8}, TensorLayout::BSHD);
    Tensor<float> bias({1, 8}, TensorLayout::BSHD);

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnNonPackedIOLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 2, 1, 1}, {16, 4, 1, 1});
    Tensor<float> y({4, 2, 1, 1}, {16, 4, 1, 1});
    Tensor<float> scale({1, 2}, {2, 1});
    Tensor<float> bias({1, 2}, {2, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsOnNonPackedAffineLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 2, 1, 1});
    Tensor<float> y({4, 2, 1, 1});
    Tensor<float> scale({1, 2}, {4, 2});
    Tensor<float> bias({1, 2}, {4, 2});

    EXPECT_THROW(GpuFpReferenceBatchnorm::fwdTraining(x, scale, bias, y, 1.0e-5, 0.1),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsIfAnySaveStatsTensorIsMissing)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 1, 1});
    Tensor<float> bias({1, 8, 1, 1});
    Tensor<float> mean({1, 8, 1, 1});

    EXPECT_THROW((GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(
                     x, scale, bias, y, 1.0e-5, 0.1, &mean, nullptr)),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormFwdTrainRefValidation, ThrowsIfAnyRunningStatsTensorIsMissing)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({4, 8, 2, 2});
    Tensor<float> y({4, 8, 2, 2});
    Tensor<float> scale({1, 8, 1, 1});
    Tensor<float> bias({1, 8, 1, 1});
    Tensor<float> prevRunningVar({1, 8, 1, 1});
    Tensor<float> nextRunningMean({1, 8, 1, 1});

    EXPECT_THROW(
        (GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                                 scale,
                                                                                 bias,
                                                                                 y,
                                                                                 1.0e-5,
                                                                                 0.1,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 nullptr,
                                                                                 &prevRunningVar,
                                                                                 &nextRunningMean,
                                                                                 nullptr)),
        std::invalid_argument);
}

// --- Test 3D/4D/5D shapes ---

TEST(TestGpuBatchnormFwdTrainRef3DShapes, Broadcast2D)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuBatchnormFwdTrain<float, float, float, float, float>(
        {3, 2, 4}, {1, 2}, TensorLayout::NCL, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRef4DShapes, Broadcast2D)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuBatchnormFwdTrain<float, float, float, float, float>(
        {3, 2, 4, 4}, {1, 2}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRef4DShapes, Broadcast3D)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuBatchnormFwdTrain<float, float, float, float, float>(
        {3, 2, 4, 4}, {1, 2, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRef5DShapes, Broadcast3D)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuBatchnormFwdTrain<float, float, float, float, float>(
        {3, 2, 4, 4, 4}, {1, 2, 1}, TensorLayout::NCDHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRef5DShapes, Broadcast4D)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuBatchnormFwdTrain<float, float, float, float, float>(
        {3, 2, 4, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCDHW, 1.0f, true, true);
}

// --- Test mixed precision ---

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, UpcastX)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = BFloat16Type;
    using ScaleBiasType = float;
    using MeanVarType = float;
    using YDataType = float;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, DowncastX)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = float;
    using ScaleBiasType = HalfType;
    using MeanVarType = HalfType;
    using YDataType = HalfType;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, UpcastY)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = HalfType;
    using ScaleBiasType = HalfType;
    using MeanVarType = HalfType;
    using YDataType = float;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, DowncastY)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = float;
    using ScaleBiasType = float;
    using MeanVarType = float;
    using YDataType = BFloat16Type;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, UpcastAffine)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = BFloat16Type;
    using ScaleBiasType = float;
    using MeanVarType = float;
    using YDataType = HalfType;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

TEST(TestGpuBatchnormFwdTrainRefMixedPrecision, DowncastAffine)
{
    SKIP_IF_NO_DEVICES();

    using XDataType = float;
    using ScaleBiasType = HalfType;
    using MeanVarType = BFloat16Type;
    using YDataType = float;
    using ComputeDataType = float;

    runGpuVsCpuBatchnormFwdTrain<XDataType, YDataType, ScaleBiasType, MeanVarType, ComputeDataType>(
        {3, 2, 4, 4}, {1, 2, 1, 1}, TensorLayout::NCHW, 1.0f, true, true);
}

// --- Test suite instantiations ---

using TestGpuBatchnormFwdTrainRef3DFp32 = BatchnormFwdTrainTestSuite<float>;
using TestGpuBatchnormFwdTrainRef3DFp16 = BatchnormFwdTrainTestSuite<HalfType>;
using TestGpuBatchnormFwdTrainRef3DBfp16 = BatchnormFwdTrainTestSuite<BFloat16Type>;
using TestGpuBatchnormFwdTrainRef4DFp32 = BatchnormFwdTrainTestSuite<float>;
using TestGpuBatchnormFwdTrainRef4DFp16 = BatchnormFwdTrainTestSuite<HalfType>;
using TestGpuBatchnormFwdTrainRef4DBfp16 = BatchnormFwdTrainTestSuite<BFloat16Type>;
using TestGpuBatchnormFwdTrainRef5DFp32 = BatchnormFwdTrainTestSuite<float>;
using TestGpuBatchnormFwdTrainRef5DFp16 = BatchnormFwdTrainTestSuite<HalfType>;
using TestGpuBatchnormFwdTrainRef5DBfp16 = BatchnormFwdTrainTestSuite<BFloat16Type>;

TEST_P(TestGpuBatchnormFwdTrainRef3DFp32, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef3DFp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef3DBfp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef4DFp32, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef4DFp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef4DBfp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef5DFp32, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef5DFp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}
TEST_P(TestGpuBatchnormFwdTrainRef5DBfp16, MatchesCpuRef)
{
    this->runBatchnormFwdTrainTest();
}

// ============================================================================
// 3D (NCL/NLC) tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(
    Quick,
    TestGpuBatchnormFwdTrainRef3DFp32,
    testing::Combine(testing::Values(TensorLayout::NCL),
                     ::testing::ValuesIn(quickCase(getBatchnormSmall3DTestCases()))));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef3DFp16,
                         testing::Combine(testing::Values(TensorLayout::NCL, TensorLayout::NLC),
                                          ::testing::ValuesIn(getBatchnormSmall3DTestCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef3DBfp16,
                         testing::Combine(testing::Values(TensorLayout::NCL, TensorLayout::NLC),
                                          ::testing::ValuesIn(getBatchnormSmall3DTestCases())));
// Medium shapes (3D/4D/5D) are fp32-only: dtype only affects per-element load/store
// conversion, already covered by the standard tier's small-shape fp16/bfp16 runs (cull principle P1).
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuBatchnormFwdTrainRef3DFp32,
    testing::Combine(testing::Values(TensorLayout::NCL, TensorLayout::NLC),
                     ::testing::ValuesIn(concatCases(getBatchnormSmall3DTestCases(),
                                                     getBatchnormMedium3DTestCases()))));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuBatchnormFwdTrainRef3DFp32,
                         testing::Combine(testing::Values(TensorLayout::NCL, TensorLayout::NLC),
                                          ::testing::ValuesIn(getBatchnormLargeEdge3DTestCases())));
INSTANTIATE_TEST_SUITE_P(
    Full,
    TestGpuBatchnormFwdTrainRef3DFp32,
    testing::Combine(testing::Values(TensorLayout::NCL, TensorLayout::NLC),
                     ::testing::ValuesIn(getBatchnormLargeStress3DTestCases())));

// ============================================================================
// 4D (NCHW/NHWC) tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef4DFp16,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          ::testing::ValuesIn(getBatchnormSmall4DTestCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef4DBfp16,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          ::testing::ValuesIn(getBatchnormSmall4DTestCases())));
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuBatchnormFwdTrainRef4DFp32,
    testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                     ::testing::ValuesIn(concatCases(getBatchnormSmall4DTestCases(),
                                                     getBatchnormMedium4DTestCases()))));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuBatchnormFwdTrainRef4DFp32,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          ::testing::ValuesIn(getBatchnormLargeEdge4DTestCases())));
INSTANTIATE_TEST_SUITE_P(
    Full,
    TestGpuBatchnormFwdTrainRef4DFp32,
    testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                     ::testing::ValuesIn(getBatchnormLargeStress4DTestCases())));

// ============================================================================
// 5D (NCDHW/NDHWC) shape tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef5DFp16,
                         testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                                          ::testing::ValuesIn(getBatchnormSmall5DTestCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormFwdTrainRef5DBfp16,
                         testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                                          ::testing::ValuesIn(getBatchnormSmall5DTestCases())));
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuBatchnormFwdTrainRef5DFp32,
    testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                     ::testing::ValuesIn(concatCases(getBatchnormSmall5DTestCases(),
                                                     getBatchnormMedium5DTestCases()))));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuBatchnormFwdTrainRef5DFp32,
                         testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                                          ::testing::ValuesIn(getBatchnormLargeEdge5DTestCases())));
INSTANTIATE_TEST_SUITE_P(
    Full,
    TestGpuBatchnormFwdTrainRef5DFp32,
    testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                     ::testing::ValuesIn(getBatchnormLargeStress5DTestCases())));

TEST(TestGpuBatchnormFwdTrainRefRunningStats, PreservesInfRunningMean)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 2, 4, 4};
    const std::vector<int64_t> affineDims = {1, 2, 1, 1};

    Tensor<float> x(dims);
    Tensor<float> scale(affineDims);
    Tensor<float> bias(affineDims);
    Tensor<float> yCpu(dims);
    Tensor<float> yGpu(dims);
    Tensor<float> meanCpu(affineDims);
    Tensor<float> meanGpu(affineDims);
    Tensor<float> invVarCpu(affineDims);
    Tensor<float> invVarGpu(affineDims);
    Tensor<float> prevRunMean(affineDims);
    Tensor<float> prevRunVar(affineDims);
    Tensor<float> nextRunMeanCpu(affineDims);
    Tensor<float> nextRunMeanGpu(affineDims);
    Tensor<float> nextRunVarCpu(affineDims);
    Tensor<float> nextRunVarGpu(affineDims);

    const auto seed = getGlobalTestSeed();
    fillWithRandomValues(x, -1.0f, 1.0f, seed);
    fillWithRandomValues(scale, -1.0f, 1.0f, seed + 1);
    fillWithRandomValues(bias, -1.0f, 1.0f, seed + 2);
    prevRunMean.setHostValue(std::numeric_limits<float>::infinity(), 0, 0, 0, 0);
    prevRunMean.setHostValue(-std::numeric_limits<float>::infinity(), 0, 1, 0, 0);
    prevRunVar.fillWithValue(1.0f);

    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();
    prevRunMean.memory().hostData();
    prevRunVar.memory().hostData();

    constexpr double EPSILON = 1e-5;
    constexpr double MOMENTUM = 0.1;
    CpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yCpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanCpu,
                                                                            &invVarCpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanCpu,
                                                                            &nextRunVarCpu);
    GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yGpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanGpu,
                                                                            &invVarGpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanGpu,
                                                                            &nextRunVarGpu);

    assertAllClose(yCpu, yGpu, getToleranceTraining<float>());
    assertAllClose(meanCpu, meanGpu, getToleranceTraining<float>());
    assertAllClose(invVarCpu, invVarGpu, getToleranceTraining<float>());
    assertAllClose(nextRunVarCpu, nextRunVarGpu, getToleranceTraining<float>());

    nextRunMeanGpu.memory().hostData();
    const float cpuPosInf = nextRunMeanCpu.getHostValue(0, 0, 0, 0);
    const float gpuPosInf = nextRunMeanGpu.getHostValue(0, 0, 0, 0);
    EXPECT_FALSE(std::isnan(cpuPosInf));
    EXPECT_FALSE(std::isnan(gpuPosInf));
    EXPECT_TRUE(std::isinf(cpuPosInf) && cpuPosInf > 0.0f);
    EXPECT_TRUE(std::isinf(gpuPosInf) && gpuPosInf > 0.0f);

    const float cpuNegInf = nextRunMeanCpu.getHostValue(0, 1, 0, 0);
    const float gpuNegInf = nextRunMeanGpu.getHostValue(0, 1, 0, 0);
    EXPECT_FALSE(std::isnan(cpuNegInf));
    EXPECT_FALSE(std::isnan(gpuNegInf));
    EXPECT_TRUE(std::isinf(cpuNegInf) && cpuNegInf < 0.0f);
    EXPECT_TRUE(std::isinf(gpuNegInf) && gpuNegInf < 0.0f);
}

TEST(TestGpuBatchnormFwdTrainRefWelford, LargeOffsetMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t K_CHANNELS = 2;
    constexpr int64_t K_SPATIAL = 32;
    const std::vector<int64_t> dims = {1, K_CHANNELS, K_SPATIAL, K_SPATIAL};
    const std::vector<int64_t> affineDims = {1, K_CHANNELS, 1, 1};

    Tensor<float> x(dims);
    Tensor<float> scale(affineDims);
    Tensor<float> bias(affineDims);
    Tensor<float> yCpu(dims);
    Tensor<float> yGpu(dims);
    Tensor<float> meanCpu(affineDims);
    Tensor<float> meanGpu(affineDims);
    Tensor<float> invVarCpu(affineDims);
    Tensor<float> invVarGpu(affineDims);
    Tensor<float> prevRunMean(affineDims);
    Tensor<float> prevRunVar(affineDims);
    Tensor<float> nextRunMeanCpu(affineDims);
    Tensor<float> nextRunMeanGpu(affineDims);
    Tensor<float> nextRunVarCpu(affineDims);
    Tensor<float> nextRunVarGpu(affineDims);

    for(int64_t c = 0; c < K_CHANNELS; ++c)
    {
        const float offset = (c == 0) ? 1e5f : -1e5f;
        scale.setHostValue((c == 0) ? 1.25f : 0.75f, 0, c, 0, 0);
        bias.setHostValue((c == 0) ? 0.5f : -0.5f, 0, c, 0, 0);
        prevRunMean.setHostValue(offset * 0.5f, 0, c, 0, 0);
        prevRunVar.setHostValue(0.8f, 0, c, 0, 0);

        for(int64_t h = 0; h < K_SPATIAL; ++h)
        {
            for(int64_t w = 0; w < K_SPATIAL; ++w)
            {
                const int64_t idx = (h * K_SPATIAL) + w;
                const float delta = (c == 0) ? static_cast<float>((idx % 13) - 6) * 0.1f
                                             : static_cast<float>((idx % 9) - 4) * 0.15f;
                x.setHostValue(offset + delta, 0, c, h, w);
            }
        }
    }

    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();
    prevRunMean.memory().hostData();
    prevRunVar.memory().hostData();

    constexpr double EPSILON = 1e-5;
    constexpr double MOMENTUM = 0.1;
    CpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yCpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanCpu,
                                                                            &invVarCpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanCpu,
                                                                            &nextRunVarCpu);
    GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yGpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanGpu,
                                                                            &invVarGpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanGpu,
                                                                            &nextRunVarGpu);

    assertAllClose(yCpu, yGpu, getToleranceTraining<float>());
    assertAllClose(meanCpu, meanGpu, 1e-2f);
    assertAllClose(invVarCpu, invVarGpu, 1e-5f);
    assertAllClose(nextRunMeanCpu, nextRunMeanGpu, 1e-2f);
    assertAllClose(nextRunVarCpu, nextRunVarGpu, getToleranceTraining<float>());
}

TEST(TestGpuBatchnormFwdTrainRefWelford, LargeChannelExtentMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t K_EXTENT = 1024;
    const std::vector<int64_t> dims = {1, 1, K_EXTENT, K_EXTENT};
    const std::vector<int64_t> affineDims = {1, 1, 1, 1};

    Tensor<float> x(dims);
    Tensor<float> scale(affineDims);
    Tensor<float> bias(affineDims);
    Tensor<float> yCpu(dims);
    Tensor<float> yGpu(dims);
    Tensor<float> meanCpu(affineDims);
    Tensor<float> meanGpu(affineDims);
    Tensor<float> invVarCpu(affineDims);
    Tensor<float> invVarGpu(affineDims);
    Tensor<float> prevRunMean(affineDims);
    Tensor<float> prevRunVar(affineDims);
    Tensor<float> nextRunMeanCpu(affineDims);
    Tensor<float> nextRunMeanGpu(affineDims);
    Tensor<float> nextRunVarCpu(affineDims);
    Tensor<float> nextRunVarGpu(affineDims);

    for(int64_t h = 0; h < K_EXTENT; ++h)
    {
        for(int64_t w = 0; w < K_EXTENT; ++w)
        {
            const int64_t idx = (h * K_EXTENT) + w;
            x.setHostValue(10.0f + static_cast<float>((idx % 17) - 8) * 0.01f, 0, 0, h, w);
        }
    }

    scale.setHostValue(1.5f, 0, 0, 0, 0);
    bias.setHostValue(-0.25f, 0, 0, 0, 0);
    prevRunMean.setHostValue(0.5f, 0, 0, 0, 0);
    prevRunVar.setHostValue(1.2f, 0, 0, 0, 0);

    x.memory().hostData();
    scale.memory().hostData();
    bias.memory().hostData();
    prevRunMean.memory().hostData();
    prevRunVar.memory().hostData();

    constexpr double EPSILON = 1e-5;
    constexpr double MOMENTUM = 0.1;
    CpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yCpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanCpu,
                                                                            &invVarCpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanCpu,
                                                                            &nextRunVarCpu);
    GpuFpReferenceBatchnorm::fwdTraining<float, float, float, float, float>(x,
                                                                            scale,
                                                                            bias,
                                                                            yGpu,
                                                                            EPSILON,
                                                                            MOMENTUM,
                                                                            &meanGpu,
                                                                            &invVarGpu,
                                                                            &prevRunMean,
                                                                            &prevRunVar,
                                                                            &nextRunMeanGpu,
                                                                            &nextRunVarGpu);

    assertAllClose(yCpu, yGpu, getToleranceTraining<float>());
    assertAllClose(meanCpu, meanGpu, 1e-5f);
    assertAllClose(invVarCpu, invVarGpu, 1e-4f);
    assertAllClose(nextRunMeanCpu, nextRunMeanGpu, 1e-5f);
    assertAllClose(nextRunVarCpu, nextRunVarGpu, 1e-5f);
}
