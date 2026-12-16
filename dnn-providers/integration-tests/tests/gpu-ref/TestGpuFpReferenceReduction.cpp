// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuReductionRefTestFixture.hpp"
#include "QuickCases.hpp"
#include <limits>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::utilities::reduction;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_gpu_ref;
using namespace gpu_reduction_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;

// --- Valid configurations ---

TEST(TestGpuReductionRefValidation, AcceptsValidParamsTensorRanks1to5)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x1D({8});
    Tensor<float> y1D({1});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x1D, y1D, ReductionMode::ADD));

    Tensor<float> x2D({2, 4});
    Tensor<float> y2D({2, 1});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x2D, y2D, ReductionMode::ADD));

    Tensor<float> x3D({2, 4, 8});
    Tensor<float> y3D({2, 1, 8});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x3D, y3D, ReductionMode::ADD));

    Tensor<float> x4D({2, 4, 8, 8});
    Tensor<float> y4D({2, 4, 1, 1});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x4D, y4D, ReductionMode::ADD));

    Tensor<float> x5D({2, 4, 8, 8, 8});
    Tensor<float> y5D({2, 1, 8, 1, 8});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x5D, y5D, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsChannelLastLayout)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> y({2, 4, 8, 1}, TensorLayout::NHWC);
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsReduceSingleAxis)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({2, 4, 1, 8});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsReduceMultipleAxes)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({1, 1, 8, 8});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsReduceAllAxes)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({1, 1, 1, 1});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsPreExistingSizeOneAxis)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 1, 8});
    Tensor<float> y({1, 4, 1, 8});
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

TEST(TestGpuReductionRefValidation, AcceptsValidParamsDifferentIOLayouts)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8}, TensorLayout::NCHW);
    Tensor<float> y({2, 4, 8, 1}, TensorLayout::NHWC);
    EXPECT_NO_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD));
}

// --- Validation throw paths ---

TEST(TestGpuReductionRefValidation, AcceptsRankOneMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const unsigned int seed = getGlobalTestSeed();

    {
        Tensor<float> x({13});
        Tensor<float> yCpu({1});
        Tensor<float> yGpu({1});
        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        x.memory().hostData();

        CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::ADD);
        GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::ADD);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }

    {
        Tensor<float> x({13}, {2});
        Tensor<float> yCpu({1}, {3});
        Tensor<float> yGpu({1}, {3});
        fillWithRandomValues(x, -2.0f, 2.0f, seed + 1);
        x.memory().hostData();

        CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::MAX_OP);
        GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::MAX_OP);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }
}

TEST(TestGpuReductionRefValidation, AcceptsRankSixSevenAndNineMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const unsigned int seed = getGlobalTestSeed();

    // Rank 6 with non-packed / permuted strides
    {
        const std::vector<int64_t> xDims = {2, 3, 2, 4, 2, 3};
        const std::vector<int64_t> yDims = {2, 1, 2, 1, 2, 1};
        Tensor<float> x(xDims, {144, 24, 72, 1, 12, 4});
        Tensor<float> yCpu(yDims, {4, 4, 1, 1, 2, 1});
        Tensor<float> yGpu(yDims, {4, 4, 1, 1, 2, 1});
        fillWithRandomValues(x, -1.0f, 1.0f, seed);
        x.memory().hostData();

        CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::ADD);
        GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::ADD);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }

    // Rank 7
    {
        const std::vector<int64_t> xDims = {2, 2, 3, 2, 2, 3, 2};
        const std::vector<int64_t> yDims = {1, 2, 1, 2, 2, 1, 2};
        Tensor<float> x(xDims);
        Tensor<float> yCpu(yDims);
        Tensor<float> yGpu(yDims);
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 1);
        x.memory().hostData();

        CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::MAX_OP);
        GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::MAX_OP);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }

    // Rank 9 (exercises ext* device metadata path for numDims > 8) with non-packed strides
    {
        const std::vector<int64_t> xDims = {2, 2, 2, 2, 2, 2, 2, 2, 3};
        const std::vector<int64_t> yDims = {2, 1, 2, 1, 2, 1, 2, 1, 3};
        Tensor<float> x(xDims, {768, 384, 192, 96, 48, 24, 12, 3, 1});
        Tensor<float> yCpu(yDims, {24, 24, 3, 12, 6, 6, 12, 3, 1});
        Tensor<float> yGpu(yDims, {24, 24, 3, 12, 6, 6, 12, 3, 1});
        fillWithRandomValues(x, -1.0f, 1.0f, seed + 2);
        x.memory().hostData();

        CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::AVG);
        GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::AVG);
        assertAllClose(yCpu, yGpu, getTolerance<float>());
    }
}

namespace
{

template <typename T>
void runNanBoundaryParityTest()
{
    using hipdnn_data_sdk::types::isnan;

    constexpr int64_t EXTENT = 512;
    const std::vector<int64_t> nanIndices = {0, 33, 257, 511};
    const std::vector<ReductionMode> modes
        = {ReductionMode::MIN_OP, ReductionMode::MAX_OP, ReductionMode::AMAX};

    for(const auto mode : modes)
    {
        for(const int64_t nanIdx : nanIndices)
        {
            Tensor<T> x({2, EXTENT});
            Tensor<T> yCpu({2, 1});
            Tensor<T> yGpu({2, 1});

            auto* xData = x.memory().hostData();
            for(int64_t i = 0; i < EXTENT; ++i)
            {
                const auto v = static_cast<float>((i % 17) - 8);
                xData[i] = static_cast<T>(v);
                xData[EXTENT + i] = static_cast<T>(v + 1.0f);
            }
            // Row 0 has NaN at nanIdx; Row 1 is clean
            xData[nanIdx] = std::numeric_limits<T>::quiet_NaN();
            x.memory().markHostModified();

            CpuFpReferenceReduction::reduce<T, T, T>(x, yCpu, mode);
            GpuFpReferenceReduction::reduce<T, T, T>(x, yGpu, mode);

            const T* cpuData = yCpu.memory().hostData();
            const T* gpuData = yGpu.memory().hostData();
            EXPECT_TRUE(isnan(cpuData[0])) << "CPU failed to propagate NaN for mode "
                                           << EnumNameReductionMode(mode) << " at idx " << nanIdx;
            EXPECT_TRUE(isnan(gpuData[0])) << "GPU failed to propagate NaN for mode "
                                           << EnumNameReductionMode(mode) << " at idx " << nanIdx;
            EXPECT_FALSE(isnan(cpuData[1]));
            EXPECT_FALSE(isnan(gpuData[1]));
            EXPECT_EQ(static_cast<float>(gpuData[1]), static_cast<float>(cpuData[1]));
        }
    }
}

} // namespace

TEST(TestGpuReductionRefValidation, PropagatesNanAtBoundariesMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    runNanBoundaryParityTest<float>();
    runNanBoundaryParityTest<double>();
    runNanBoundaryParityTest<HalfType>();
    runNanBoundaryParityTest<BFloat16Type>();
}

TEST(TestGpuReductionRefValidation, MatchesCpuRefOutputExceedingMaxGrid)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t OUTPUT_COUNT = 65537;
    Tensor<float> x({OUTPUT_COUNT, 2});
    Tensor<float> yCpu({OUTPUT_COUNT, 1});
    Tensor<float> yGpu({OUTPUT_COUNT, 1});

    auto* xHost = x.memory().hostData();
    for(int64_t i = 0; i < OUTPUT_COUNT; ++i)
    {
        const float base = static_cast<float>((i % 11) - 5) * 0.25f;
        xHost[2 * i] = base;
        xHost[(2 * i) + 1] = base + 0.5f;
    }
    x.memory().markHostModified();

    CpuFpReferenceReduction::reduce<float, float, double>(x, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<float, float, double>(x, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, reduction::getTolerance<float>());
}

TEST(TestGpuReductionRefValidation, ThrowsOnOutputRankMismatch)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({2, 4, 8});

    EXPECT_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD),
                 std::invalid_argument);
}

TEST(TestGpuReductionRefValidation, ThrowsOnOutputDimNeitherOneNorMatchingInput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({2, 4, 1, 4});
    EXPECT_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD),
                 std::invalid_argument);
}

TEST(TestGpuReductionRefValidation, ThrowsOnOutputDimLargerThanInput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({2, 8, 8, 1});
    EXPECT_THROW(GpuFpReferenceReduction::reduce<float>(x, y, ReductionMode::ADD),
                 std::invalid_argument);
}

TEST(TestGpuReductionRefValidation, ThrowsOnUnsupportedMode)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 4, 8, 8});
    Tensor<float> y({2, 4, 8, 1});

    EXPECT_THROW(GpuFpReferenceReduction::reduce<float>(x, y, static_cast<ReductionMode>(99)),
                 std::invalid_argument);
}

// -- Data type tests ---

TEST(TestGpuReductionRefMixedType, FloatInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 1});
    Tensor<float> yGpu({2, 3, 4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<float, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<float, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuReductionRefMixedType, HalfInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 1});
    Tensor<float> yGpu({2, 3, 4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<HalfType, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<HalfType, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuReductionRefMixedType, HalfInputHalfOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<HalfType> xTensor({2, 3, 4, 4});
    Tensor<HalfType> yCpu({2, 3, 4, 1});
    Tensor<HalfType> yGpu({2, 3, 4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<HalfType, HalfType, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<HalfType, HalfType, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<HalfType>());
}

TEST(TestGpuReductionRefMixedType, BfloatInputFloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<float> yCpu({2, 3, 4, 1});
    Tensor<float> yGpu({2, 3, 4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<BFloat16Type, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<BFloat16Type, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuReductionRefMixedType, BfloatInputBfloatOutput)
{
    SKIP_IF_NO_DEVICES();

    Tensor<BFloat16Type> xTensor({2, 3, 4, 4});
    Tensor<BFloat16Type> yCpu({2, 3, 4, 1});
    Tensor<BFloat16Type> yGpu({2, 3, 4, 1});

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(
        xTensor, static_cast<BFloat16Type>(-1.0f), static_cast<BFloat16Type>(1.0f), seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<BFloat16Type, BFloat16Type, double>(
        xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<BFloat16Type, BFloat16Type, double>(
        xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<BFloat16Type>());
}

// --- Channel last layout tests ---

TEST(TestGpuReductionRefChannelLast, MatchesCpuRefReducingSpatialAxes)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 1, 1}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<float, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<float, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuReductionRefChannelLast, MatchesCpuRefReducingChannelAxis)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yCpu({2, 1, 8, 8}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 1, 8, 8}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<float, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<float, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

TEST(TestGpuReductionRefChannelLast, MatchesCpuRefDifferentIOLayouts)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> xTensor({2, 4, 8, 8}, TensorLayout::NCHW);
    Tensor<float> yCpu({2, 4, 1, 1}, TensorLayout::NHWC);
    Tensor<float> yGpu({2, 4, 1, 1}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<float, float, double>(xTensor, yCpu, ReductionMode::ADD);
    GpuFpReferenceReduction::reduce<float, float, double>(xTensor, yGpu, ReductionMode::ADD);

    assertAllClose(yCpu, yGpu, getTolerance<float>());
}

// --- Test suite instantiations ---

using TestGpuReductionRef4DFp32 = ReductionTestSuite<float>;
using TestGpuReductionRef4DFp16 = ReductionTestSuite<HalfType>;
using TestGpuReductionRef4DBfp16 = ReductionTestSuite<BFloat16Type>;
using TestGpuReductionRef5DFp32 = ReductionTestSuite<float>;
using TestGpuReductionRef5DFp16 = ReductionTestSuite<HalfType>;
using TestGpuReductionRef5DBfp16 = ReductionTestSuite<BFloat16Type>;

TEST_P(TestGpuReductionRef4DFp32, MatchesCpuRef)
{
    this->runReductionTest();
}
TEST_P(TestGpuReductionRef4DFp16, MatchesCpuRef)
{
    this->runReductionTest();
}
TEST_P(TestGpuReductionRef4DBfp16, MatchesCpuRef)
{
    this->runReductionTest();
}
TEST_P(TestGpuReductionRef5DFp32, MatchesCpuRef)
{
    this->runReductionTest();
}
TEST_P(TestGpuReductionRef5DFp16, MatchesCpuRef)
{
    this->runReductionTest();
}
TEST_P(TestGpuReductionRef5DBfp16, MatchesCpuRef)
{
    this->runReductionTest();
}

// ============================================================================
// 4D tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuReductionRef4DFp16,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionSmall4DShapes(),
                                                                    getReduction4DLayouts(),
                                                                    getReductionModes())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuReductionRef4DBfp16,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionSmall4DShapes(),
                                                                    getReduction4DLayouts(),
                                                                    getReductionModes())));
// Medium shapes are fp32-only: dtype enters only via per-element load/store conversion (P1);
// Fp16/Bfp16 are covered by the standard tier's small-shape run. The fp32 fixture runs the small
// cases followed by the medium cases in one instantiation.
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuReductionRef4DFp32,
    ::testing::ValuesIn(concatCases(makeReductionTestCases(getReductionSmall4DShapes(),
                                                           getReduction4DLayouts(),
                                                           getReductionModes()),
                                    makeReductionTestCases(getReductionMedium4DShapes(),
                                                           getReduction4DLayouts(),
                                                           getReductionModes()))));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuReductionRef4DFp32,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionLarge4DShapes(),
                                                                    getReduction4DLayouts(),
                                                                    getReductionModes())));

// ============================================================================
// 5D tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuReductionRef5DFp16,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionSmall5DShapes(),
                                                                    getReduction5DLayouts(),
                                                                    getReductionModes())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuReductionRef5DBfp16,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionSmall5DShapes(),
                                                                    getReduction5DLayouts(),
                                                                    getReductionModes())));
// Medium shapes are fp32-only: dtype enters only via per-element load/store conversion (P1);
// Fp16/Bfp16 are covered by the standard tier's small-shape run. The fp32 fixture runs the small
// cases followed by the medium cases in one instantiation.
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuReductionRef5DFp32,
    ::testing::ValuesIn(concatCases(makeReductionTestCases(getReductionSmall5DShapes(),
                                                           getReduction5DLayouts(),
                                                           getReductionModes()),
                                    makeReductionTestCases(getReductionMedium5DShapes(),
                                                           getReduction5DLayouts(),
                                                           getReductionModes()))));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuReductionRef5DFp32,
                         ::testing::ValuesIn(makeReductionTestCases(getReductionLarge5DShapes(),
                                                                    getReduction5DLayouts(),
                                                                    getReductionModes())));
