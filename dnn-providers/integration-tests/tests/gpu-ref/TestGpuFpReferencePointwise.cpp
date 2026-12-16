// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "GpuPointwiseRefTestFixture.hpp"
#include "PointwiseShapeCatalog.hpp"
#include "QuickCases.hpp"
#include <hipdnn_data_sdk/utilities/Tensor.hpp>

using namespace gpu_pointwise_ref_test;

using HalfType = hipdnn_data_sdk::types::half;
using BFloat16Type = hipdnn_data_sdk::types::bfloat16;
using Fp8e4m3Type = hipdnn_data_sdk::types::fp8_e4m3;
using Fp8e5m2Type = hipdnn_data_sdk::types::fp8_e5m2;

// --- Test mixed layouts ---

TEST(TestGpuPointwiseMixedLayouts, Unary)
{
    SKIP_IF_NO_DEVICES();

    // Input and output tensor have different layout
    Tensor<float> inputTensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> outputCpuTensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<float> outputGpuTensor({1, 3, 2, 2}, TensorLayout::NCHW);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseMixedLayouts, Binary)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different layouts
    Tensor<float> input0Tensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> input1Tensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<float> outputCpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> outputGpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseMixedLayouts, BinaryMax)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different layouts
    Tensor<float> input0Tensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> input1Tensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<float> outputCpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> outputGpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::MAX_OP;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseMixedLayouts, Compare)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different layouts
    Tensor<float> input0Tensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> input1Tensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<bool> outputCpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<bool> outputGpuTensor({1, 3, 2, 2}, TensorLayout::NHWC);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::CMP_GT;
    CpuReferencePointwiseImpl<bool, double, float, float>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<bool, float, float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseMixedLayouts, Ternary)
{
    SKIP_IF_NO_DEVICES();

    // The inputs and the output use different layouts
    Tensor<float> input0Tensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> input1Tensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<bool> maskTensor({1, 3, 2, 2}, TensorLayout::NHWC);
    Tensor<float> outputCpuTensor({1, 3, 2, 2}, TensorLayout::NCHW);
    Tensor<float> outputGpuTensor({1, 3, 2, 2}, TensorLayout::NCHW);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, float, float, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

// --- Test mixed types ---

TEST(TestGpuPointwiseMixedTypes, UnaryUpcast)
{
    SKIP_IF_NO_DEVICES();

    // Input and output tensor have different types
    Tensor<HalfType> inputTensor({1, 3, 2, 2});
    Tensor<float> outputCpuTensor({1, 3, 2, 2});
    Tensor<float> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, HalfType{-fillRange}, HalfType{fillRange}, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(outputCpuTensor,
                   outputGpuTensor,
                   getDynamicTolerance<float, HalfType>(operation, fillRange));
}

TEST(TestGpuPointwiseMixedTypes, UnaryDowncast)
{
    SKIP_IF_NO_DEVICES();

    // Input and output tensor have different types
    Tensor<HalfType> inputTensor({1, 3, 2, 2});
    Tensor<BFloat16Type> outputCpuTensor({1, 3, 2, 2});
    Tensor<BFloat16Type> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, HalfType{-fillRange}, HalfType{fillRange}, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<BFloat16Type, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<BFloat16Type>(operation, outputGpuTensor, inputTensor);

    assertAllClose(outputCpuTensor,
                   outputGpuTensor,
                   getDynamicTolerance<BFloat16Type, HalfType>(operation, fillRange));
}

TEST(TestGpuPointwiseMixedTypes, BinaryMixedInputs)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different types
    Tensor<HalfType> input0Tensor({1, 3, 2, 2});
    Tensor<BFloat16Type> input1Tensor({1, 3, 2, 2});
    Tensor<float> outputCpuTensor({1, 3, 2, 2});
    Tensor<float> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, HalfType{-fillRange}, HalfType{fillRange}, seed);
    fillWithRandomValues(input1Tensor, BFloat16Type{-fillRange}, BFloat16Type{fillRange}, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(outputCpuTensor,
                   outputGpuTensor,
                   getDynamicTolerance<float, HalfType>(operation, fillRange));
}

namespace
{
// A FLOAT input0 with a narrow input1, the operand types of a FLOAT matmul output plus a narrow
// bias, computed in FLOAT or in the narrow type.
template <typename OutputType, typename Input1Type, typename ComputeType = float>
void runFloatInputNarrowBiasAdd()
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({1, 3, 2, 2});
    Tensor<Input1Type> input1Tensor({1, 3, 2, 2});
    Tensor<OutputType> outputCpuTensor({1, 3, 2, 2});
    Tensor<OutputType> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, Input1Type{-fillRange}, Input1Type{fillRange}, seed);

    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<OutputType, ComputeType, Input1Type>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<OutputType, float, Input1Type, ComputeType>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(outputCpuTensor,
                   outputGpuTensor,
                   getDynamicTolerance<OutputType, Input1Type>(operation, fillRange));
}
} // namespace

TEST(TestGpuPointwiseMixedTypes, AddFloatInputHalfBiasHalfOutput)
{
    runFloatInputNarrowBiasAdd<HalfType, HalfType>();
}

TEST(TestGpuPointwiseMixedTypes, AddFloatInputBfloat16BiasBfloat16Output)
{
    runFloatInputNarrowBiasAdd<BFloat16Type, BFloat16Type>();
}

TEST(TestGpuPointwiseMixedTypes, AddFloatInputHalfBiasFloatOutput)
{
    runFloatInputNarrowBiasAdd<float, HalfType>();
}

TEST(TestGpuPointwiseMixedTypes, AddFloatInputBfloat16BiasFloatOutput)
{
    runFloatInputNarrowBiasAdd<float, BFloat16Type>();
}

TEST(TestGpuPointwiseMixedTypes, AddFloatInputHalfBiasFloatOutputHalfCompute)
{
    runFloatInputNarrowBiasAdd<float, HalfType, HalfType>();
}

TEST(TestGpuPointwiseMixedTypes, AddFloatInputBfloat16BiasFloatOutputBfloat16Compute)
{
    runFloatInputNarrowBiasAdd<float, BFloat16Type, BFloat16Type>();
}

TEST(TestGpuPointwiseMixedTypes, BinaryMinMixedInputs)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different types
    Tensor<HalfType> input0Tensor({1, 3, 2, 2});
    Tensor<BFloat16Type> input1Tensor({1, 3, 2, 2});
    Tensor<float> outputCpuTensor({1, 3, 2, 2});
    Tensor<float> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, HalfType{-fillRange}, HalfType{fillRange}, seed);
    fillWithRandomValues(input1Tensor, BFloat16Type{-fillRange}, BFloat16Type{fillRange}, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::MIN_OP;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseMixedTypes, CompareMixedInputs)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different types, output is boolean
    Tensor<HalfType> input0Tensor({1, 3, 2, 2});
    Tensor<BFloat16Type> input1Tensor({1, 3, 2, 2});
    Tensor<bool> outputCpuTensor({1, 3, 2, 2});
    Tensor<bool> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, HalfType{-fillRange}, HalfType{fillRange}, seed);
    fillWithRandomValues(input1Tensor, BFloat16Type{-fillRange}, BFloat16Type{fillRange}, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    for(const auto operation : {PointwiseMode::CMP_GT,
                                PointwiseMode::CMP_GE,
                                PointwiseMode::CMP_LT,
                                PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_NEQ})
    {
        CpuReferencePointwiseImpl<bool, double, HalfType, BFloat16Type>::pointwiseCompute(
            operation, outputCpuTensor, input0Tensor, input1Tensor);

        GpuReferencePointwise::pointwiseCompute<bool, HalfType, BFloat16Type>(
            operation, outputGpuTensor, input0Tensor, input1Tensor);

        assertAllEqual(outputCpuTensor, outputGpuTensor);
    }
}

TEST(TestGpuPointwiseMixedTypes, CompareFloatAndDoubleInputs)
{
    SKIP_IF_NO_DEVICES();

    // A FLOAT operand beside a DOUBLE one, in either order, compared in DOUBLE
    Tensor<float> floatTensor({1, 3, 2, 2});
    Tensor<double> doubleTensor({1, 3, 2, 2});
    Tensor<bool> outputCpuTensor({1, 3, 2, 2});
    Tensor<bool> outputGpuTensor({1, 3, 2, 2});

    fillWithRandomValues(floatTensor, -1.0f, 1.0f, getGlobalTestSeed());

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    floatTensor.memory().hostData();

    // The doubles equal the floats on some elements and are 1e-9 above them on the others, which
    // only a comparison in DOUBLE tells apart
    for(int64_t c = 0; c < 3; ++c)
    {
        for(int64_t h = 0; h < 2; ++h)
        {
            for(int64_t w = 0; w < 2; ++w)
            {
                const auto value = static_cast<double>(floatTensor.getHostValue(0, c, h, w));
                doubleTensor.setHostValue((h + w) % 2 == 0 ? value : value + 1e-9, 0, c, h, w);
            }
        }
    }

    for(const auto operation : {PointwiseMode::CMP_GT,
                                PointwiseMode::CMP_GE,
                                PointwiseMode::CMP_LT,
                                PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_NEQ})
    {
        CpuReferencePointwiseImpl<bool, double, float, double>::pointwiseCompute(
            operation, outputCpuTensor, floatTensor, doubleTensor);
        GpuReferencePointwise::pointwiseCompute<bool, float, double, double>(
            operation, outputGpuTensor, floatTensor, doubleTensor);
        assertAllEqual(outputCpuTensor, outputGpuTensor);

        CpuReferencePointwiseImpl<bool, double, double, float>::pointwiseCompute(
            operation, outputCpuTensor, doubleTensor, floatTensor);
        GpuReferencePointwise::pointwiseCompute<bool, double, float, double>(
            operation, outputGpuTensor, doubleTensor, floatTensor);
        assertAllEqual(outputCpuTensor, outputGpuTensor);
    }
}

TEST(TestGpuPointwiseMixedTypes, CompareInt32)
{
    SKIP_IF_NO_DEVICES();

    Tensor<int32_t> input0Tensor({1, 1, 2, 2});
    Tensor<int32_t> input1Tensor({1, 1, 2, 2});
    Tensor<bool> outputGpuTensor({1, 1, 2, 2});

    // 16777217 is not representable as a float, so these only compare correctly when two
    // integral inputs are compared exactly rather than through the float compute type
    input0Tensor.setHostValue(16777217, 0, 0, 0, 0);
    input1Tensor.setHostValue(16777216, 0, 0, 0, 0);
    input0Tensor.setHostValue(16777216, 0, 0, 0, 1);
    input1Tensor.setHostValue(16777217, 0, 0, 0, 1);
    input0Tensor.setHostValue(-3, 0, 0, 1, 0);
    input1Tensor.setHostValue(-4, 0, 0, 1, 0);
    input0Tensor.setHostValue(5, 0, 0, 1, 1);
    input1Tensor.setHostValue(5, 0, 0, 1, 1);

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_GT, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 1));

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_GE, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 1));

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_LT, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 1));

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_LE, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 1));

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_EQ, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 1));

    GpuReferencePointwise::pointwiseCompute<bool, int32_t, int32_t, float>(
        PointwiseMode::CMP_NEQ, outputGpuTensor, input0Tensor, input1Tensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 0));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 0, 1));
    EXPECT_TRUE(outputGpuTensor.getHostValue(0, 0, 1, 0));
    EXPECT_FALSE(outputGpuTensor.getHostValue(0, 0, 1, 1));
}

TEST(TestGpuPointwiseMixedTypes, TernaryMixedInputs)
{
    SKIP_IF_NO_DEVICES();

    // Input tensors have different types, output is a third type
    Tensor<HalfType> input0Tensor({1, 3, 2, 2});
    Tensor<BFloat16Type> input1Tensor({1, 3, 2, 2});
    Tensor<bool> maskTensor({1, 3, 2, 2});
    Tensor<float> outputCpuTensor({1, 3, 2, 2});
    Tensor<float> outputGpuTensor({1, 3, 2, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, HalfType{-fillRange}, HalfType{fillRange}, seed);
    fillWithRandomValues(input1Tensor, BFloat16Type{-fillRange}, BFloat16Type{fillRange}, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, HalfType, BFloat16Type, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, HalfType, BFloat16Type, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseMixedTypes, TernaryInt32)
{
    SKIP_IF_NO_DEVICES();

    Tensor<int32_t> input0Tensor({1, 1, 2, 2});
    Tensor<int32_t> input1Tensor({1, 1, 2, 2});
    Tensor<bool> maskTensor({1, 1, 2, 2});
    Tensor<int32_t> outputGpuTensor({1, 1, 2, 2});

    input0Tensor.setHostValue(10, 0, 0, 0, 0);
    input0Tensor.setHostValue(11, 0, 0, 0, 1);
    input0Tensor.setHostValue(12, 0, 0, 1, 0);
    input0Tensor.setHostValue(13, 0, 0, 1, 1);
    input1Tensor.setHostValue(-10, 0, 0, 0, 0);
    input1Tensor.setHostValue(-11, 0, 0, 0, 1);
    input1Tensor.setHostValue(-12, 0, 0, 1, 0);
    input1Tensor.setHostValue(-13, 0, 0, 1, 1);
    maskTensor.setHostValue(true, 0, 0, 0, 0);
    maskTensor.setHostValue(false, 0, 0, 0, 1);
    maskTensor.setHostValue(false, 0, 0, 1, 0);
    maskTensor.setHostValue(true, 0, 0, 1, 1);

    GpuReferencePointwise::pointwiseCompute<int32_t, int32_t, int32_t, bool>(
        PointwiseMode::BINARY_SELECT, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    // Non-const access to migrate the result back to the host
    outputGpuTensor.memory().hostData();

    EXPECT_EQ(outputGpuTensor.getHostValue(0, 0, 0, 0), 10);
    EXPECT_EQ(outputGpuTensor.getHostValue(0, 0, 0, 1), -11);
    EXPECT_EQ(outputGpuTensor.getHostValue(0, 0, 1, 0), -12);
    EXPECT_EQ(outputGpuTensor.getHostValue(0, 0, 1, 1), 13);
}

// --- Test 1D/2D/3D shapes ---

TEST(TestGpuPointwise1DShapes, Unary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({3});
    Tensor<float> outputCpuTensor({3});
    Tensor<float> outputGpuTensor({3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise1DShapes, Binary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3});
    Tensor<float> input1Tensor({3});
    Tensor<float> outputCpuTensor({3});
    Tensor<float> outputGpuTensor({3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise1DShapes, Compare)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3});
    Tensor<float> input1Tensor({3});
    Tensor<bool> outputCpuTensor({3});
    Tensor<bool> outputGpuTensor({3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::CMP_GT;
    CpuReferencePointwiseImpl<bool, double, float, float>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<bool, float, float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise1DShapes, Ternary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3});
    Tensor<float> input1Tensor({3});
    Tensor<bool> maskTensor({3});
    Tensor<float> outputCpuTensor({3});
    Tensor<float> outputGpuTensor({3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, float, float, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise1DShapes, GenIndex)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> outputCpuTensor({3});
    Tensor<float> outputGpuTensor({3});

    const auto operation = PointwiseMode::GEN_INDEX;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(operation, outputCpuTensor, 0);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, 0);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise2DShapes, Unary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({3, 2});
    Tensor<float> outputCpuTensor({3, 2});
    Tensor<float> outputGpuTensor({3, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise2DShapes, Binary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2});
    Tensor<float> input1Tensor({3, 2});
    Tensor<float> outputCpuTensor({3, 2});
    Tensor<float> outputGpuTensor({3, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise2DShapes, Compare)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2});
    Tensor<float> input1Tensor({3, 2});
    Tensor<bool> outputCpuTensor({3, 2});
    Tensor<bool> outputGpuTensor({3, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::CMP_GT;
    CpuReferencePointwiseImpl<bool, double, float, float>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<bool, float, float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise2DShapes, Ternary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2});
    Tensor<float> input1Tensor({3, 2});
    Tensor<bool> maskTensor({3, 2});
    Tensor<float> outputCpuTensor({3, 2});
    Tensor<float> outputGpuTensor({3, 2});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, float, float, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise2DShapes, GenIndex)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> outputCpuTensor({3, 2});
    Tensor<float> outputGpuTensor({3, 2});

    const auto operation = PointwiseMode::GEN_INDEX;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(operation, outputCpuTensor, 1);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, 1);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise3DShapes, Unary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({3, 2, 4});
    Tensor<float> outputCpuTensor({3, 2, 4});
    Tensor<float> outputGpuTensor({3, 2, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise3DShapes, Binary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2, 4});
    Tensor<float> input1Tensor({3, 2, 4});
    Tensor<float> outputCpuTensor({3, 2, 4});
    Tensor<float> outputGpuTensor({3, 2, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ADD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwise3DShapes, Compare)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2, 4});
    Tensor<float> input1Tensor({3, 2, 4});
    Tensor<bool> outputCpuTensor({3, 2, 4});
    Tensor<bool> outputGpuTensor({3, 2, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::CMP_GT;
    CpuReferencePointwiseImpl<bool, double, float, float>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<bool, float, float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise3DShapes, Ternary)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({3, 2, 4});
    Tensor<float> input1Tensor({3, 2, 4});
    Tensor<bool> maskTensor({3, 2, 4});
    Tensor<float> outputCpuTensor({3, 2, 4});
    Tensor<float> outputGpuTensor({3, 2, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, float, float, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwise3DShapes, GenIndex)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> outputCpuTensor({3, 2, 4});
    Tensor<float> outputGpuTensor({3, 2, 4});

    const auto operation = PointwiseMode::GEN_INDEX;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(operation, outputCpuTensor, 2);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, 2);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

// Edge case tests with DISABLED_ prefix to avoid running in CI.
// Run the tests manually with --gtest_also_run_disabled_tests
// --gtest_filter=*ExceedsInt32MaxElements* flags.
TEST(TestGpuPointwise5DShapes, DISABLED_ExceedsInt32MaxElements)
{
    SKIP_IF_NO_DEVICES();
    // Test with 2,487,206,250 elements, which is greater than 2,147,483,647 INT32_MAX
    Tensor<float> inputTensor({255, 255, 255, 50, 3});
    Tensor<float> outputCpuTensor({255, 255, 255, 50, 3});
    Tensor<float> outputGpuTensor({255, 255, 255, 50, 3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

// --- Test validation ---

TEST(TestGpuPointwiseValidation, UnaryNotBroadcastable)
{
    SKIP_IF_NO_DEVICES();

    const auto operation = PointwiseMode::ABS;

    // Not broadcastable if output tensor has less dimensions than input
    {
        Tensor<float> inputTensor({1, 3, 2, 4});
        Tensor<float> outputTensor({3, 2, 4});
        EXPECT_THROW(GpuReferencePointwise::pointwiseCompute(operation, outputTensor, inputTensor),
                     std::invalid_argument);
    }

    // Not broadcastable if dims mismatch and input is not 1
    {
        Tensor<float> inputTensor({1, 3, 2, 2});
        Tensor<float> outputTensor({1, 3, 2, 4});
        EXPECT_THROW(GpuReferencePointwise::pointwiseCompute(operation, outputTensor, inputTensor),
                     std::invalid_argument);
    }
}

TEST(TestGpuPointwiseValidation, ExceedsMaxDim)
{
    SKIP_IF_NO_DEVICES();

    // Max dimension of pointwise is 5
    Tensor<float> inputTensor({3, 1, 2, 3, 2, 4});
    Tensor<float> outputTensor({3, 1, 2, 3, 2, 4});
    EXPECT_THROW(
        GpuReferencePointwise::pointwiseCompute(PointwiseMode::ABS, outputTensor, inputTensor),
        std::invalid_argument);
}

TEST(TestGpuPointwiseValidation, InvalidUnaryOp)
{
    SKIP_IF_NO_DEVICES();

    // MUL is a binary operation rather than a unary operation
    Tensor<float> inputTensor({2, 3, 2, 4});
    Tensor<float> outputTensor({2, 3, 2, 4});
    EXPECT_THROW(
        GpuReferencePointwise::pointwiseCompute(PointwiseMode::MUL, outputTensor, inputTensor),
        std::invalid_argument);
}

TEST(TestGpuPointwiseValidation, InvalidBinaryOp)
{
    SKIP_IF_NO_DEVICES();

    // ABS is a unary operation rather than a binary operation
    Tensor<float> input1Tensor({2, 3, 2, 4});
    Tensor<float> input2Tensor({2, 3, 2, 4});
    Tensor<float> outputTensor({2, 3, 2, 4});
    EXPECT_THROW(GpuReferencePointwise::pointwiseCompute(
                     PointwiseMode::ABS, outputTensor, input1Tensor, input2Tensor),
                 std::invalid_argument);
}

TEST(TestGpuPointwiseValidation, InvalidTernaryOp)
{
    SKIP_IF_NO_DEVICES();

    // ADD is a binary operation rather than a ternary operation
    Tensor<float> input0Tensor({2, 3, 2, 4});
    Tensor<float> input1Tensor({2, 3, 2, 4});
    Tensor<bool> maskTensor({2, 3, 2, 4});
    Tensor<float> outputTensor({2, 3, 2, 4});
    EXPECT_THROW((GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
                     PointwiseMode::ADD, outputTensor, input0Tensor, input1Tensor, maskTensor)),
                 std::invalid_argument);
}

TEST(TestGpuPointwiseValidation, TernaryNotBroadcastable)
{
    SKIP_IF_NO_DEVICES();

    const auto operation = PointwiseMode::BINARY_SELECT;
    Tensor<float> outputTensor({1, 3, 2, 4});

    // Not broadcastable if the mask dims mismatch and are not 1
    {
        Tensor<float> input0Tensor({1, 3, 2, 4});
        Tensor<float> input1Tensor({1, 3, 2, 4});
        Tensor<bool> maskTensor({1, 3, 2, 2});
        EXPECT_THROW((GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
                         operation, outputTensor, input0Tensor, input1Tensor, maskTensor)),
                     std::invalid_argument);
    }

    // Not broadcastable if input1 dims mismatch and are not 1
    {
        Tensor<float> input0Tensor({1, 3, 2, 4});
        Tensor<float> input1Tensor({1, 3, 2, 2});
        Tensor<bool> maskTensor({1, 3, 2, 4});
        EXPECT_THROW((GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
                         operation, outputTensor, input0Tensor, input1Tensor, maskTensor)),
                     std::invalid_argument);
    }
}

TEST(TestGpuPointwiseValidation, InvalidGenIndexOp)
{
    SKIP_IF_NO_DEVICES();

    // ADD is a binary operation rather than a gen index operation
    Tensor<float> outputTensor({2, 3, 2, 4});
    EXPECT_THROW(
        (GpuReferencePointwise::pointwiseCompute<float>(PointwiseMode::ADD, outputTensor, 0)),
        std::invalid_argument);
}

// --- Test broadcasting ---

TEST(TestGpuPointwiseBroadcast, Broadcast2D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [3, 1] -> [3,4]
    Tensor<float> inputTensor({3, 1});
    Tensor<float> outputGpuTensor({3, 4});
    Tensor<float> outputCpuTensor({3, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ABS;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor);

    GpuReferencePointwise::pointwiseCompute<float>(operation, outputGpuTensor, inputTensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, Broadcast2DImplicitLeading)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [4] + [3,4] -> [3,4]
    Tensor<float> input1Tensor({4});
    Tensor<float> input2Tensor({3, 4});
    Tensor<float> outputGpuTensor({3, 4});
    Tensor<float> outputCpuTensor({3, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input2Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input1Tensor.memory().hostData();
    input2Tensor.memory().hostData();

    const auto operation = PointwiseMode::MUL;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input1Tensor, input2Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input1Tensor, input2Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, Broadcast3D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2,3,4] + [1,3,1] -> [2,3,4]
    Tensor<float> input1Tensor({2, 3, 4});
    Tensor<float> input2Tensor({1, 3, 1});
    Tensor<float> outputGpuTensor({2, 3, 4});
    Tensor<float> outputCpuTensor({2, 3, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input2Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input1Tensor.memory().hostData();
    input2Tensor.memory().hostData();

    const auto operation = PointwiseMode::MUL;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input1Tensor, input2Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input1Tensor, input2Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, Broadcast3DImplicitLeading)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2,3,4] + [3,1] -> [2,3,4]
    Tensor<float> input1Tensor({2, 3, 4});
    Tensor<float> input2Tensor({3, 1});
    Tensor<float> outputGpuTensor({2, 3, 4});
    Tensor<float> outputCpuTensor({2, 3, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input2Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input1Tensor.memory().hostData();
    input2Tensor.memory().hostData();

    const auto operation = PointwiseMode::MUL;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input1Tensor, input2Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input1Tensor, input2Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, Broadcast4D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2,1,3,1] + [1,2,1,4] -> [2,2,3,4]
    Tensor<float> input1Tensor({2, 1, 3, 1});
    Tensor<float> input2Tensor({1, 2, 1, 4});
    Tensor<float> outputGpuTensor({2, 2, 3, 4});
    Tensor<float> outputCpuTensor({2, 2, 3, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input2Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input1Tensor.memory().hostData();
    input2Tensor.memory().hostData();

    const auto operation = PointwiseMode::MUL;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input1Tensor, input2Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input1Tensor, input2Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, Broadcast5D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2,3,2,2,2] + [1,3,1,1,1] -> [2,3,2,2,2]
    Tensor<float> input1Tensor({2, 3, 2, 2, 2}, TensorLayout::NDHWC);
    Tensor<float> input2Tensor({1, 3, 1, 1, 1}, TensorLayout::NDHWC);
    Tensor<float> outputGpuTensor({2, 3, 2, 2, 2}, TensorLayout::NDHWC);
    Tensor<float> outputCpuTensor({2, 3, 2, 2, 2}, TensorLayout::NDHWC);

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input2Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input1Tensor.memory().hostData();
    input2Tensor.memory().hostData();

    const auto operation = PointwiseMode::MUL;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input1Tensor, input2Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input1Tensor, input2Tensor);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseBroadcast, BinaryBroadcast3D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [4, 1, 3] and [1, 5, 3] -> [4, 5, 3]
    Tensor<float> input0Tensor({4, 1, 3});
    Tensor<float> input1Tensor({1, 5, 3});
    Tensor<float> outputCpuTensor({4, 5, 3});
    Tensor<float> outputGpuTensor({4, 5, 3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::MAX_OP;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseBroadcast, BinaryMinBroadcast3D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [4, 1, 3] and [1, 5, 3] -> [4, 5, 3]
    Tensor<float> input0Tensor({4, 1, 3});
    Tensor<float> input1Tensor({1, 5, 3});
    Tensor<float> outputCpuTensor({4, 5, 3});
    Tensor<float> outputGpuTensor({4, 5, 3});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::MIN_OP;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseBroadcast, CompareBroadcast4D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2, 1, 4, 1] and [1, 3, 1, 5] -> [2, 3, 4, 5]
    Tensor<float> input0Tensor({2, 1, 4, 1});
    Tensor<float> input1Tensor({1, 3, 1, 5});
    Tensor<bool> outputCpuTensor({2, 3, 4, 5});
    Tensor<bool> outputGpuTensor({2, 3, 4, 5});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::CMP_GT;
    CpuReferencePointwiseImpl<bool, double, float, float>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor);

    GpuReferencePointwise::pointwiseCompute<bool, float, float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

TEST(TestGpuPointwiseBroadcast, TernaryBroadcast5D)
{
    SKIP_IF_NO_DEVICES();

    // broadcast [2, 1, 3, 1, 4], [1, 5, 1, 2, 1] and mask [3, 1, 4] -> [2, 5, 3, 2, 4]
    Tensor<float> input0Tensor({2, 1, 3, 1, 4});
    Tensor<float> input1Tensor({1, 5, 1, 2, 1});
    Tensor<bool> maskTensor({3, 1, 4});
    Tensor<float> outputCpuTensor({2, 5, 3, 2, 4});
    Tensor<float> outputGpuTensor({2, 5, 3, 2, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed + 1);
    fillMaskWithAlternatingValues(maskTensor);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::BINARY_SELECT;
    CpuReferencePointwiseImpl<float, double, float, float, bool>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, maskTensor);

    GpuReferencePointwise::pointwiseCompute<float, float, float, bool>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, maskTensor);

    assertAllEqual(outputCpuTensor, outputGpuTensor);
}

// --- Test fp16 and bf16 compute types ---

TEST(TestGpuPointwiseOwnTypeComputeFp64, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<double, double>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp32, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<float, float>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp16, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<HalfType, HalfType>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeBfp16, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<BFloat16Type, BFloat16Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e4m3, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<Fp8e4m3Type, Fp8e4m3Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e5m2, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::IDENTITY,     PointwiseMode::ABS,
                                PointwiseMode::NEG,          PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD,  PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,     PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,    PointwiseMode::EXP,
                                PointwiseMode::LOG,          PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,        PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,          PointwiseMode::TAN,
                                PointwiseMode::ERF,          PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,        PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD, PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<Fp8e5m2Type, Fp8e5m2Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeInt32, Unary)
{
    SKIP_IF_NO_DEVICES();

    // The range of 4 keeps LOG, SQRT, RSQRT and RECIPROCAL (whose lower bound is a quarter of it)
    // away from 0, and an infinity converts to an integer differently on the CPU and the GPU
    for(const auto operation : {PointwiseMode::IDENTITY,    PointwiseMode::ABS,
                                PointwiseMode::NEG,         PointwiseMode::RELU_FWD,
                                PointwiseMode::SIGMOID_FWD, PointwiseMode::TANH_FWD,
                                PointwiseMode::GELU_FWD,    PointwiseMode::GELU_APPROX_TANH_FWD,
                                PointwiseMode::SWISH_FWD,   PointwiseMode::EXP,
                                PointwiseMode::LOG,         PointwiseMode::SQRT,
                                PointwiseMode::RSQRT,       PointwiseMode::RECIPROCAL,
                                PointwiseMode::SIN,         PointwiseMode::TAN,
                                PointwiseMode::ERF,         PointwiseMode::CEIL,
                                PointwiseMode::FLOOR,       PointwiseMode::ELU_FWD,
                                PointwiseMode::SOFTPLUS_FWD})
    {
        runGpuVsCpuPointwiseUnary<int, float>(operation, {1, 3, 4, 4}, 4.0f);
    }
}

TEST(TestGpuPointwiseOwnTypeComputeBool, Unary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::LOGICAL_NOT})
    {
        runGpuVsCpuPointwiseUnary<bool, bool>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp64, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD,   PointwiseMode::ELU_BWD,
                                PointwiseMode::SOFTPLUS_BWD})
    {
        runGpuVsCpuPointwiseBinary<double, double>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp32, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD,   PointwiseMode::ELU_BWD,
                                PointwiseMode::SOFTPLUS_BWD})
    {
        runGpuVsCpuPointwiseBinary<float, float>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp16, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD,   PointwiseMode::ELU_BWD,
                                PointwiseMode::SOFTPLUS_BWD})
    {
        runGpuVsCpuPointwiseBinary<HalfType, HalfType>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeBfp16, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD,   PointwiseMode::ELU_BWD,
                                PointwiseMode::SOFTPLUS_BWD})
    {
        runGpuVsCpuPointwiseBinary<BFloat16Type, BFloat16Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e4m3, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD})
    {
        runGpuVsCpuPointwiseBinary<Fp8e4m3Type, Fp8e4m3Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e5m2, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD})
    {
        runGpuVsCpuPointwiseBinary<Fp8e5m2Type, Fp8e5m2Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeInt32, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::ADD,         PointwiseMode::SUB,
                                PointwiseMode::MUL,         PointwiseMode::SIGMOID_BWD,
                                PointwiseMode::TANH_BWD,    PointwiseMode::RELU_BWD,
                                PointwiseMode::MAX_OP,      PointwiseMode::MIN_OP,
                                PointwiseMode::CMP_GT,      PointwiseMode::DIV,
                                PointwiseMode::ADD_SQUARE,  PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,      PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,      PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR,
                                PointwiseMode::GELU_BWD,    PointwiseMode::GELU_APPROX_TANH_BWD,
                                PointwiseMode::SWISH_BWD,   PointwiseMode::ELU_BWD,
                                PointwiseMode::SOFTPLUS_BWD})
    {
        runGpuVsCpuPointwiseBinary<int, int>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeBool, Binary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::LOGICAL_AND, PointwiseMode::LOGICAL_OR})
    {
        runGpuVsCpuPointwiseBinary<bool, bool>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp64, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<double>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp32, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<float>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp16, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<HalfType>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeBfp16, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<BFloat16Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e4m3, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<Fp8e4m3Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeFp8e5m2, Ternary)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::BINARY_SELECT})
    {
        runGpuVsCpuPointwiseTernary<Fp8e5m2Type>(operation, {1, 3, 4, 4});
    }
}

TEST(TestGpuPointwiseOwnTypeComputeInt32, GenIndex)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::GEN_INDEX})
    {
        runGpuVsCpuPointwiseGenIndex<int>(operation, {1, 3, 4, 4});
    }
}

// --- Test activation parameters ---

TEST(TestGpuPointwiseRefSwishForward, WithBetaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::SWISH_FWD;
    const float beta = 2.0f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor, 0.f, 0.f, 0.f, beta);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, inputTensor, 0.f, 0.f, 0.f, beta);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseRefSwishBackward, WithBetaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({1, 1, 4, 4});
    Tensor<float> input1Tensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 1.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::SWISH_BWD;
    const float beta = 2.0f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, beta);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, beta);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseRefRELuForward, WithVals)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({1, 2, 2, 2});
    Tensor<float> outputCpuTensor({1, 2, 2, 2});
    Tensor<float> outputGpuTensor({1, 2, 2, 2});

    // Fill with values that will test all three regions: below lower_clip, between clips, above upper_clip
    inputTensor.setHostValue(-5.0f, 0, 0, 0, 0); // below lower_clip
    inputTensor.setHostValue(-1.0f, 0, 0, 0, 1); // between clips
    inputTensor.setHostValue(2.0f, 0, 0, 1, 0); // between clips
    inputTensor.setHostValue(5.0f, 0, 0, 1, 1); // above upper_clip
    inputTensor.setHostValue(-2.0f, 0, 1, 0, 0); // at lower_clip
    inputTensor.setHostValue(0.0f, 0, 1, 0, 1); // between clips
    inputTensor.setHostValue(4.0f, 0, 1, 1, 0); // at upper_clip
    inputTensor.setHostValue(1.0f, 0, 1, 1, 1); // between clips

    const float lowerClip = -2.0f;
    const float upperClip = 4.0f;
    const float lowerSlope = 0.1f;

    const auto operation = PointwiseMode::RELU_FWD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor, lowerClip, upperClip, lowerSlope);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, inputTensor, lowerClip, upperClip, lowerSlope);

    assertAllClose(outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, 5.0f));
}

TEST(TestGpuPointwiseRefRELuBackward, WithVals)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({1, 2, 2, 2});
    Tensor<float> input1Tensor({1, 2, 2, 2});
    Tensor<float> outputCpuTensor({1, 2, 2, 2});
    Tensor<float> outputGpuTensor({1, 2, 2, 2});

    // Fill forward input with values that will test all three regions: below lower_clip, between clips, above upper_clip
    input0Tensor.setHostValue(-5.0f, 0, 0, 0, 0); // below lower_clip
    input0Tensor.setHostValue(-1.0f, 0, 0, 0, 1); // between clips
    input0Tensor.setHostValue(2.0f, 0, 0, 1, 0); // between clips
    input0Tensor.setHostValue(5.0f, 0, 0, 1, 1); // above upper_clip
    input0Tensor.setHostValue(-2.0f, 0, 1, 0, 0); // at lower_clip
    input0Tensor.setHostValue(0.0f, 0, 1, 0, 1); // between clips
    input0Tensor.setHostValue(4.0f, 0, 1, 1, 0); // at upper_clip
    input0Tensor.setHostValue(1.0f, 0, 1, 1, 1); // between clips

    input1Tensor.setHostValue(2.0f, 0, 0, 0, 0);
    input1Tensor.setHostValue(1.5f, 0, 0, 0, 1);
    input1Tensor.setHostValue(3.0f, 0, 0, 1, 0);
    input1Tensor.setHostValue(1.0f, 0, 0, 1, 1);
    input1Tensor.setHostValue(2.5f, 0, 1, 0, 0);
    input1Tensor.setHostValue(4.0f, 0, 1, 0, 1);
    input1Tensor.setHostValue(1.5f, 0, 1, 1, 0);
    input1Tensor.setHostValue(3.0f, 0, 1, 1, 1);

    const float lowerClip = -2.f;
    const float upperClip = 4.f;
    const float lowerSlope = 0.1f;

    const auto operation = PointwiseMode::RELU_BWD;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, lowerClip, upperClip, lowerSlope);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, lowerClip, upperClip, lowerSlope);
    assertAllClose(outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, 5.0f));
}

TEST(TestGpuPointwiseRefEluForward, WithAlphaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 3.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::ELU_FWD;
    const float alpha = 2.5f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor, 0.f, 0.f, 0.f, 1.f, alpha);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, inputTensor, 0.f, 0.f, 0.f, 1.f, alpha);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseRefEluBackward, WithAlphaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({1, 1, 4, 4});
    Tensor<float> input1Tensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 3.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::ELU_BWD;
    const float alpha = 2.5f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, 1.f, alpha);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, 1.f, alpha);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseRefSoftplusForward, WithBetaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> inputTensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    // Spread the values so that some are above the threshold where softplus falls back to x
    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 12.0f;
    fillWithRandomValues(inputTensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    const auto operation = PointwiseMode::SOFTPLUS_FWD;
    const float beta = 2.0f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, inputTensor, 0.f, 0.f, 0.f, 1.f, 1.f, beta);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, inputTensor, 0.f, 0.f, 0.f, 1.f, 1.f, beta);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

TEST(TestGpuPointwiseRefSoftplusBackward, WithBetaVal)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> input0Tensor({1, 1, 4, 4});
    Tensor<float> input1Tensor({1, 1, 4, 4});
    Tensor<float> outputCpuTensor({1, 1, 4, 4});
    Tensor<float> outputGpuTensor({1, 1, 4, 4});

    // Spread the values so that some are above the threshold where softplus falls back to x
    const unsigned int seed = getGlobalTestSeed();
    const float fillRange = 12.0f;
    fillWithRandomValues(input0Tensor, -fillRange, fillRange, seed);
    fillWithRandomValues(input1Tensor, -fillRange, fillRange, seed);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    const auto operation = PointwiseMode::SOFTPLUS_BWD;
    const float beta = 2.0f;
    CpuReferencePointwiseImpl<float, double>::pointwiseCompute(
        operation, outputCpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, 1.f, 1.f, beta);

    GpuReferencePointwise::pointwiseCompute<float>(
        operation, outputGpuTensor, input0Tensor, input1Tensor, 0.f, 0.f, 0.f, 1.f, 1.f, beta);

    assertAllClose(
        outputCpuTensor, outputGpuTensor, getDynamicTolerance<float>(operation, fillRange));
}

// --- Test NaN and infinity handling ---

// The CPU reference uses std::max and std::min: a NaN first operand propagates and a NaN second
// operand is dropped.
TEST(TestGpuPointwiseSpecialValues, Max)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<float>(PointwiseMode::MAX_OP);
}

TEST(TestGpuPointwiseSpecialValues, Min)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<float>(PointwiseMode::MIN_OP);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareGreater)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_GT);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareEqual)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_EQ);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareGreaterEqual)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_GE);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareLessEqual)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_LE);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareLess)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_LT);
}

// Every ordered comparison with NaN is false
TEST(TestGpuPointwiseSpecialValues, CompareNotEqual)
{
    SKIP_IF_NO_DEVICES();

    runGpuVsCpuPointwiseBinarySpecialValues<bool>(PointwiseMode::CMP_NEQ);
}

// FP8 operands (E4M3 and E5M2) compare numerically too: -0 equals 0 and a NaN equals nothing, itself
// included. In LOGICAL_* -0 is false and NaN is true.
TEST(TestGpuPointwiseSpecialValues, Fp8e4m3CompareAndLogical)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::CMP_GT,
                                PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,
                                PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,
                                PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND,
                                PointwiseMode::LOGICAL_OR})
    {
        runGpuVsCpuPointwiseBinarySpecialValues<bool, Fp8e4m3Type>(operation);
    }
}

TEST(TestGpuPointwiseSpecialValues, Fp8e5m2CompareAndLogical)
{
    SKIP_IF_NO_DEVICES();

    for(const auto operation : {PointwiseMode::CMP_GT,
                                PointwiseMode::CMP_EQ,
                                PointwiseMode::CMP_GE,
                                PointwiseMode::CMP_LE,
                                PointwiseMode::CMP_LT,
                                PointwiseMode::CMP_NEQ,
                                PointwiseMode::LOGICAL_AND,
                                PointwiseMode::LOGICAL_OR})
    {
        runGpuVsCpuPointwiseBinarySpecialValues<bool, Fp8e5m2Type>(operation);
    }
}

// --- Test suite instantiations ---

using TestGpuPointwiseUnaryRef4DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseUnaryRef5DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseBinaryRef4DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseCompareRef4DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseBinaryRef5DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseCompareRef5DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseUnaryRef4DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseUnaryRef5DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseBinaryRef4DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseCompareRef4DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseBinaryRef5DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseCompareRef5DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseUnaryRef4DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseUnaryRef5DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseBinaryRef4DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseCompareRef4DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseBinaryRef5DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseCompareRef5DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseUnaryRef4DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseUnaryRef5DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseBinaryRef4DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseCompareRef4DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseBinaryRef5DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseCompareRef5DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseUnaryRef4DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseUnaryRef5DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseBinaryRef4DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseCompareRef4DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseBinaryRef5DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseCompareRef5DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseUnaryRef4DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseUnaryRef5DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseBinaryRef4DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseCompareRef4DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseBinaryRef5DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseCompareRef5DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseUnarySpecialValuesFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseUnarySpecialValuesBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseUnarySpecialValuesFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseUnarySpecialValuesFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseUnarySpecialValuesFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseUnarySpecialValuesFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseTernaryRef4DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseTernaryRef5DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseTernaryRef4DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseTernaryRef5DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseTernaryRef4DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseTernaryRef5DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseTernaryRef4DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseTernaryRef5DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseTernaryRef4DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseTernaryRef5DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseTernaryRef4DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseTernaryRef5DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseGenIndexRef4DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseGenIndexRef5DFp16 = PointwiseTestSuite<HalfType>;
using TestGpuPointwiseGenIndexRef4DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseGenIndexRef5DBfp16 = PointwiseTestSuite<BFloat16Type>;
using TestGpuPointwiseGenIndexRef4DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseGenIndexRef5DFp8e4m3 = PointwiseTestSuite<Fp8e4m3Type>;
using TestGpuPointwiseGenIndexRef4DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseGenIndexRef5DFp8e5m2 = PointwiseTestSuite<Fp8e5m2Type>;
using TestGpuPointwiseGenIndexRef4DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseGenIndexRef5DFp32 = PointwiseTestSuite<float>;
using TestGpuPointwiseGenIndexRef4DFp64 = PointwiseTestSuite<double>;
using TestGpuPointwiseGenIndexRef5DFp64 = PointwiseTestSuite<double>;

TEST_P(TestGpuPointwiseUnaryRef4DFp16, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DFp16, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DFp16, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DFp16, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DFp16, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DFp16, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseUnaryRef4DBfp16, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DBfp16, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DBfp16, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DBfp16, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DBfp16, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DBfp16, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseUnaryRef4DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseUnaryRef4DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseUnaryRef4DFp32, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DFp32, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DFp32, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DFp32, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DFp32, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DFp32, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseUnaryRef4DFp64, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseUnaryRef5DFp64, MatchesCpuRef)
{
    this->runPointwiseUnaryTest();
}

TEST_P(TestGpuPointwiseBinaryRef4DFp64, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef4DFp64, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseBinaryRef5DFp64, MatchesCpuRef)
{
    this->runPointwiseBinaryTest();
}

TEST_P(TestGpuPointwiseCompareRef5DFp64, MatchesCpuRef)
{
    this->runPointwiseCompareTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DFp16, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DFp16, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DBfp16, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DBfp16, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DFp32, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DFp32, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef4DFp64, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseTernaryRef5DFp64, MatchesCpuRef)
{
    this->runPointwiseTernaryTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DFp16, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DFp16, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DBfp16, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DBfp16, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DFp32, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DFp32, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef4DFp64, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseGenIndexRef5DFp64, MatchesCpuRef)
{
    this->runPointwiseGenIndexTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesFp16, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesBfp16, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesFp8e4m3, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesFp8e5m2, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesFp32, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

TEST_P(TestGpuPointwiseUnarySpecialValuesFp64, MatchesCpuRef)
{
    this->runPointwiseUnarySpecialValuesTest();
}

// ============================================================================
// 4D tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuPointwiseBinaryRef4DFp32,
                         ::testing::ValuesIn(quickCase(getSmall4dCoreBinaryPointwiseCases())));
// The extended modes compile kernels the core modes do not, so their small fp32 cases run in the
// standard tier.
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnaryRef4DFp64,
                         ::testing::ValuesIn(getSmall4dExtendedUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseBinaryRef4DFp64,
                         ::testing::ValuesIn(getSmall4dExtendedBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseCompareRef4DFp64,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseTernaryRef4DFp64,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseGenIndexRef4DFp64,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnaryRef4DFp32,
                         ::testing::ValuesIn(getSmall4dExtendedUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseBinaryRef4DFp32,
                         ::testing::ValuesIn(getSmall4dExtendedBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseCompareRef4DFp32,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseTernaryRef4DFp32,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseGenIndexRef4DFp32,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef4DFp16,
                         ::testing::ValuesIn(getSmall4dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef4DFp16,
                         ::testing::ValuesIn(getSmall4dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef4DFp16,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef4DFp16,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef4DFp16,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef4DBfp16,
                         ::testing::ValuesIn(getSmall4dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef4DBfp16,
                         ::testing::ValuesIn(getSmall4dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef4DBfp16,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef4DBfp16,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef4DBfp16,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef4DFp8e4m3,
                         ::testing::ValuesIn(getSmall4dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef4DFp8e4m3,
                         ::testing::ValuesIn(getSmall4dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef4DFp8e4m3,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef4DFp8e4m3,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef4DFp8e4m3,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef4DFp8e5m2,
                         ::testing::ValuesIn(getSmall4dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef4DFp8e5m2,
                         ::testing::ValuesIn(getSmall4dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef4DFp8e5m2,
                         ::testing::ValuesIn(getSmall4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef4DFp8e5m2,
                         ::testing::ValuesIn(getSmall4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef4DFp8e5m2,
                         ::testing::ValuesIn(getSmall4dGenIndexPointwiseCases()));
// Medium shapes are fp32-only: dtype enters only via per-element load/store conversion (P1);
// Fp64/Fp16/Bfp16/Fp8e4m3/Fp8e5m2 are covered by the standard tier's small-shape run. The fp32 core-mode fixtures run
// the small cases followed by the medium cases in one instantiation.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef4DFp32,
                         ::testing::ValuesIn(concatCases(getSmall4dCoreUnaryPointwiseCases(),
                                                         getMedium4dUnaryPointwiseCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef4DFp32,
                         ::testing::ValuesIn(concatCases(getSmall4dCoreBinaryPointwiseCases(),
                                                         getMedium4dBinaryPointwiseCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef4DFp32,
                         ::testing::ValuesIn(getMedium4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef4DFp32,
                         ::testing::ValuesIn(getMedium4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef4DFp32,
                         ::testing::ValuesIn(getMedium4dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseUnaryRef4DFp32,
                         ::testing::ValuesIn(getLarge4dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseBinaryRef4DFp32,
                         ::testing::ValuesIn(getLarge4dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseCompareRef4DFp32,
                         ::testing::ValuesIn(getLarge4dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseTernaryRef4DFp32,
                         ::testing::ValuesIn(getLarge4dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseGenIndexRef4DFp32,
                         ::testing::ValuesIn(getLarge4dGenIndexPointwiseCases()));

// ============================================================================
// 5D tests
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Quick,
                         TestGpuPointwiseUnaryRef5DFp32,
                         ::testing::ValuesIn(quickCase(getSmall5dCoreUnaryPointwiseCases())));
// The extended modes compile kernels the core modes do not, so their small fp32 cases run in the
// standard tier.
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnaryRef5DFp64,
                         ::testing::ValuesIn(getSmall5dExtendedUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseBinaryRef5DFp64,
                         ::testing::ValuesIn(getSmall5dExtendedBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseCompareRef5DFp64,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseTernaryRef5DFp64,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseGenIndexRef5DFp64,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnaryRef5DFp32,
                         ::testing::ValuesIn(getSmall5dExtendedUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseBinaryRef5DFp32,
                         ::testing::ValuesIn(getSmall5dExtendedBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseCompareRef5DFp32,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseTernaryRef5DFp32,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseGenIndexRef5DFp32,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef5DFp16,
                         ::testing::ValuesIn(getSmall5dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef5DFp16,
                         ::testing::ValuesIn(getSmall5dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef5DFp16,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef5DFp16,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef5DFp16,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef5DBfp16,
                         ::testing::ValuesIn(getSmall5dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef5DBfp16,
                         ::testing::ValuesIn(getSmall5dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef5DBfp16,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef5DBfp16,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef5DBfp16,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef5DFp8e4m3,
                         ::testing::ValuesIn(getSmall5dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef5DFp8e4m3,
                         ::testing::ValuesIn(getSmall5dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef5DFp8e4m3,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef5DFp8e4m3,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef5DFp8e4m3,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef5DFp8e5m2,
                         ::testing::ValuesIn(getSmall5dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef5DFp8e5m2,
                         ::testing::ValuesIn(getSmall5dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef5DFp8e5m2,
                         ::testing::ValuesIn(getSmall5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef5DFp8e5m2,
                         ::testing::ValuesIn(getSmall5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef5DFp8e5m2,
                         ::testing::ValuesIn(getSmall5dGenIndexPointwiseCases()));
// Medium shapes are fp32-only: dtype enters only via per-element load/store conversion (P1);
// Fp64/Fp16/Bfp16/Fp8e4m3/Fp8e5m2 are covered by the standard tier's small-shape run. The fp32 core-mode fixtures run
// the small cases followed by the medium cases in one instantiation.
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnaryRef5DFp32,
                         ::testing::ValuesIn(concatCases(getSmall5dCoreUnaryPointwiseCases(),
                                                         getMedium5dUnaryPointwiseCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseBinaryRef5DFp32,
                         ::testing::ValuesIn(concatCases(getSmall5dCoreBinaryPointwiseCases(),
                                                         getMedium5dBinaryPointwiseCases())));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseCompareRef5DFp32,
                         ::testing::ValuesIn(getMedium5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseTernaryRef5DFp32,
                         ::testing::ValuesIn(getMedium5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseGenIndexRef5DFp32,
                         ::testing::ValuesIn(getMedium5dGenIndexPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseUnaryRef5DFp32,
                         ::testing::ValuesIn(getLarge5dUnaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseBinaryRef5DFp32,
                         ::testing::ValuesIn(getLarge5dBinaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseCompareRef5DFp32,
                         ::testing::ValuesIn(getLarge5dComparePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseTernaryRef5DFp32,
                         ::testing::ValuesIn(getLarge5dTernaryPointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuPointwiseGenIndexRef5DFp32,
                         ::testing::ValuesIn(getLarge5dGenIndexPointwiseCases()));

// ============================================================================
// Special values (signed zeros, NaN, infinities, a negative number)
// ============================================================================

INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnarySpecialValuesFp64,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(StandardSmall,
                         TestGpuPointwiseUnarySpecialValuesFp32,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnarySpecialValuesFp16,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnarySpecialValuesBfp16,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnarySpecialValuesFp8e4m3,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuPointwiseUnarySpecialValuesFp8e5m2,
                         ::testing::ValuesIn(getUnarySpecialValuePointwiseCases()));
