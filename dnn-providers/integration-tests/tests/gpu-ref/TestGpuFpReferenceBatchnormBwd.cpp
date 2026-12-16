// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuBatchnormBwdRefTestFixture.hpp"
#include "QuickCases.hpp"

using namespace hipdnn_data_sdk::types;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_gpu_ref;
using namespace hipdnn_test_sdk::utilities;
using namespace gpu_batchnorm_bwd_ref_test;
using namespace gpu_batchnorm_ref_test;

namespace
{

template <typename DataType>
using BatchnormBwdPureTestSuite
    = BatchnormBwdTestSuite<DataType, DataType, DataType, DataType, DataType, float>;

using TestGpuBatchnormBwdRefFp32 = BatchnormBwdPureTestSuite<float>;
using TestGpuBatchnormBwdRefFp16 = BatchnormBwdPureTestSuite<half>;
using TestGpuBatchnormBwdRefBfp16 = BatchnormBwdPureTestSuite<bfloat16>;
using TestGpuBatchnormBwdRefUpcast
    = BatchnormBwdTestSuite<half, bfloat16, float, float, float, float>;
using TestGpuBatchnormBwdRefDowncast
    = BatchnormBwdTestSuite<float, float, half, half, bfloat16, float>;
using TestGpuBatchnormBwdRefDouble
    = BatchnormBwdTestSuite<double, double, double, double, double, double>;

TEST_P(TestGpuBatchnormBwdRefFp32, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

TEST_P(TestGpuBatchnormBwdRefFp16, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

TEST_P(TestGpuBatchnormBwdRefBfp16, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

TEST_P(TestGpuBatchnormBwdRefUpcast, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

TEST_P(TestGpuBatchnormBwdRefDowncast, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

TEST_P(TestGpuBatchnormBwdRefDouble, MatchesCpuRef)
{
    this->runBatchnormBwdTest();
}

const std::vector<BatchnormTestCase> QUICK_4D_CASES = {{{2, 3, 4, 5}}};
const std::vector<BatchnormTestCase> STANDARD_4D_CASES = {{{4, 3, 17, 19}}};
const std::vector<BatchnormTestCase> STANDARD_5D_CASES = {{{3, 2, 5, 7, 11}}};

INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuBatchnormBwdRefFp32,
                         testing::Combine(testing::Values(TensorLayout::NCHW),
                                          testing::ValuesIn(quickCase(QUICK_4D_CASES)),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormBwdRefFp32,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormBwdRefFp16,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuBatchnormBwdRefBfp16,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));

INSTANTIATE_TEST_SUITE_P(Standard4DGridStride,
                         TestGpuBatchnormBwdRefFp32,
                         testing::Combine(testing::Values(TensorLayout::NCHW, TensorLayout::NHWC),
                                          testing::ValuesIn(STANDARD_4D_CASES),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(Standard5DGridStride,
                         TestGpuBatchnormBwdRefFp32,
                         testing::Combine(testing::Values(TensorLayout::NCDHW, TensorLayout::NDHWC),
                                          testing::ValuesIn(STANDARD_5D_CASES),
                                          testing::Bool()));

INSTANTIATE_TEST_SUITE_P(StandardMixedPrecisionUpcast,
                         TestGpuBatchnormBwdRefUpcast,
                         testing::Combine(testing::Values(TensorLayout::NHWC),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(StandardMixedPrecisionDowncast,
                         TestGpuBatchnormBwdRefDowncast,
                         testing::Combine(testing::Values(TensorLayout::NCHW),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(ComprehensiveDouble,
                         TestGpuBatchnormBwdRefDouble,
                         testing::Combine(testing::Values(TensorLayout::NCHW),
                                          testing::ValuesIn(QUICK_4D_CASES),
                                          testing::Bool()));

TEST(TestGpuBatchnormBwdRefValidation, AcceptsRanksThreeThroughFiveAndAffineBroadcast)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> dy3D({2, 4, 8});
    Tensor<float> x3D({2, 4, 8});
    Tensor<float> scale3D({1, 4});
    Tensor<float> dx3D({2, 4, 8});
    Tensor<float> dscale3D({1, 4, 1});
    Tensor<float> dbias3D({1, 4, 1, 1});
    EXPECT_NO_THROW(GpuFpReferenceBatchnorm::backward(dy3D, x3D, scale3D, dx3D, dscale3D, dbias3D));

    runGpuVsCpuBatchnormBackward<float, float, float, float, float, float>(
        {2, 4, 3, 5}, TensorLayout::NHWC, true);
    runGpuVsCpuBatchnormBackward<float, float, float, float, float, float>(
        {2, 4, 2, 3, 5}, TensorLayout::NCDHW, false);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsIncompleteSavedStats)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4});
    Tensor<float> x({2, 3, 4});
    Tensor<float> scale({1, 3, 1});
    Tensor<float> dx({2, 3, 4});
    Tensor<float> dscale({1, 3, 1});
    Tensor<float> dbias({1, 3, 1});
    Tensor<float> mean({1, 3, 1});

    EXPECT_THROW((GpuFpReferenceBatchnorm::backward<float, float, float, float, float, float>(
                     dy, x, scale, dx, dscale, dbias, &mean, nullptr)),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsInputRankOutsideThreeThroughFive)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3});
    Tensor<float> x({2, 3});
    Tensor<float> scale({1, 3});
    Tensor<float> dx({2, 3});
    Tensor<float> dscale({1, 3});
    Tensor<float> dbias({1, 3});

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsMismatchedIoShapes)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4, 4});
    Tensor<float> x({2, 3, 4, 4});
    Tensor<float> scale({1, 3, 1, 1});
    Tensor<float> dx({2, 3, 4, 3});
    Tensor<float> dscale({1, 3, 1, 1});
    Tensor<float> dbias({1, 3, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsMismatchedDyShape)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4, 3});
    Tensor<float> x({2, 3, 4, 4});
    Tensor<float> scale({1, 3, 1, 1});
    Tensor<float> dx({2, 3, 4, 4});
    Tensor<float> dscale({1, 3, 1, 1});
    Tensor<float> dbias({1, 3, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsNonChannelOnlyAffineShape)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4, 4});
    Tensor<float> x({2, 3, 4, 4});
    Tensor<float> scale({1, 3, 2, 1});
    Tensor<float> dx({2, 3, 4, 4});
    Tensor<float> dscale({1, 3, 1, 1});
    Tensor<float> dbias({1, 3, 1, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsInconsistentLayout)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4, 4}, TensorLayout::NCHW);
    Tensor<float> x({2, 3, 4, 4}, TensorLayout::NHWC);
    Tensor<float> scale({1, 3, 1, 1}, TensorLayout::NHWC);
    Tensor<float> dx({2, 3, 4, 4}, TensorLayout::NHWC);
    Tensor<float> dscale({1, 3, 1, 1}, TensorLayout::NHWC);
    Tensor<float> dbias({1, 3, 1, 1}, TensorLayout::NHWC);

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefValidation, RejectsNonPackedInput)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> dy({2, 3, 4}, {12, 4, 1});
    Tensor<float> x({2, 3, 4}, {24, 8, 1});
    Tensor<float> scale({1, 3}, {3, 1});
    Tensor<float> dx({2, 3, 4}, {12, 4, 1});
    Tensor<float> dscale({1, 3}, {3, 1});
    Tensor<float> dbias({1, 3}, {3, 1});

    EXPECT_THROW(GpuFpReferenceBatchnorm::backward(dy, x, scale, dx, dscale, dbias),
                 std::invalid_argument);
}

TEST(TestGpuBatchnormBwdRefWelford, LargeOffsetMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t K_CHANNELS = 2;
    constexpr int64_t K_SPATIAL = 32;
    const std::vector<int64_t> dims = {1, K_CHANNELS, K_SPATIAL, K_SPATIAL};
    const std::vector<int64_t> affineDims = {1, K_CHANNELS, 1, 1};

    Tensor<float> dy(dims);
    Tensor<float> x(dims);
    Tensor<float> scale(affineDims);
    Tensor<float> dxCpu(dims);
    Tensor<float> dxGpu(dims);
    Tensor<float> dscaleCpu(affineDims);
    Tensor<float> dscaleGpu(affineDims);
    Tensor<float> dbiasCpu(affineDims);
    Tensor<float> dbiasGpu(affineDims);

    for(int64_t c = 0; c < K_CHANNELS; ++c)
    {
        const float offset = (c == 0) ? 1e5f : -1e5f;
        scale.setHostValue((c == 0) ? 1.25f : 0.75f, 0, c, 0, 0);

        for(int64_t h = 0; h < K_SPATIAL; ++h)
        {
            for(int64_t w = 0; w < K_SPATIAL; ++w)
            {
                const int64_t idx = (h * K_SPATIAL) + w;
                const float delta = (c == 0) ? static_cast<float>((idx % 13) - 6) * 0.1f
                                             : static_cast<float>((idx % 9) - 4) * 0.15f;
                const float dyVal = static_cast<float>((idx % 7) - 3) * 0.1f;
                x.setHostValue(offset + delta, 0, c, h, w);
                dy.setHostValue(dyVal, 0, c, h, w);
            }
        }
    }

    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();

    constexpr double EPSILON = 1e-5;
    CpuFpReferenceBatchnorm::backward<float, float, float, float, float, float>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, nullptr, nullptr, EPSILON);
    GpuFpReferenceBatchnorm::backward<float, float, float, float, float, float>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, nullptr, nullptr, EPSILON);

    assertAllClose(dxCpu, dxGpu, getToleranceBackward<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getToleranceBackward<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getToleranceBackward<float>());
}

TEST(TestGpuBatchnormBwdRefWelford, LargeChannelExtentMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t K_EXTENT = 1024;
    const std::vector<int64_t> dims = {1, 1, K_EXTENT, K_EXTENT};
    const std::vector<int64_t> affineDims = {1, 1, 1, 1};

    Tensor<float> dy(dims);
    Tensor<float> x(dims);
    Tensor<float> scale(affineDims);
    Tensor<float> dxCpu(dims);
    Tensor<float> dxGpu(dims);
    Tensor<float> dscaleCpu(affineDims);
    Tensor<float> dscaleGpu(affineDims);
    Tensor<float> dbiasCpu(affineDims);
    Tensor<float> dbiasGpu(affineDims);

    for(int64_t h = 0; h < K_EXTENT; ++h)
    {
        for(int64_t w = 0; w < K_EXTENT; ++w)
        {
            const int64_t idx = (h * K_EXTENT) + w;
            x.setHostValue(10.0f + static_cast<float>((idx % 17) - 8) * 0.01f, 0, 0, h, w);
            dy.setHostValue(static_cast<float>((idx % 11) - 5) * 0.05f, 0, 0, h, w);
        }
    }
    scale.setHostValue(1.5f, 0, 0, 0, 0);

    dy.memory().hostData();
    x.memory().hostData();
    scale.memory().hostData();

    constexpr double EPSILON = 1e-5;
    CpuFpReferenceBatchnorm::backward<float, float, float, float, float, float>(
        dy, x, scale, dxCpu, dscaleCpu, dbiasCpu, nullptr, nullptr, EPSILON);
    GpuFpReferenceBatchnorm::backward<float, float, float, float, float, float>(
        dy, x, scale, dxGpu, dscaleGpu, dbiasGpu, nullptr, nullptr, EPSILON);

    assertAllClose(dxCpu, dxGpu, getToleranceBackward<float>());
    assertAllClose(dscaleCpu, dscaleGpu, getToleranceBackward<float>());
    assertAllClose(dbiasCpu, dbiasGpu, getToleranceBackward<float>());
}

} // namespace
