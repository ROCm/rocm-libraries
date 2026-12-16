// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceBlockScale.hpp>
#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleDequantize.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleQuantize.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <cmath>
#include <vector>

using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::fp4_e2m1;
using hipdnn_data_sdk::types::fp6_e2m3;
using hipdnn_data_sdk::types::fp6_e3m2;
using hipdnn_data_sdk::types::fp8_e4m3;
using hipdnn_data_sdk::types::fp8_e5m2;
using hipdnn_data_sdk::types::fp8_e8m0;
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_gpu_ref::GpuFpReferenceBlockScale;
using hipdnn_test_sdk::utilities::CpuFpReferenceBlockScaleDequantize;
using hipdnn_test_sdk::utilities::CpuFpReferenceBlockScaleQuantize;

TEST(TestGpuFpReferenceBlockScale, QuantizeMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> cpuX({2, 5});
    Tensor<int8_t> cpuY({2, 5});
    Tensor<float> cpuScale({2, 3});
    Tensor<float> gpuX({2, 5});
    Tensor<int8_t> gpuY({2, 5});
    Tensor<float> gpuScale({2, 3});

    const std::vector<float> values{-3.0f, -1.0f, 2.0f, 8.0f, 0.0f, 1.0f, 7.0f, -4.0f, 2.5f, -0.5f};
    cpuX.fillWithData(values.data(), values.size() * sizeof(float));
    gpuX.fillWithData(values.data(), values.size() * sizeof(float));
    CpuFpReferenceBlockScaleQuantize::quantize(cpuX, cpuY, cpuScale, 2, 1);
    gpuX.memory().hostData();
    GpuFpReferenceBlockScale::quantize(gpuX, gpuY, gpuScale, 2, 1);
    gpuY.memory().hostData();
    gpuScale.memory().hostData();

    for(int64_t row = 0; row < 2; ++row)
    {
        for(int64_t column = 0; column < 5; ++column)
        {
            EXPECT_EQ(gpuY.getHostValue(row, column), cpuY.getHostValue(row, column));
        }
        for(int64_t block = 0; block < 3; ++block)
        {
            EXPECT_EQ(gpuScale.getHostValue(row, block), cpuScale.getHostValue(row, block));
        }
    }

    const std::vector<float> expectedScales{
        0x1.83060ep-6f, 0x1.02040ap-4f, 0.0f, 0x1.c38710p-5f, 0x1.02040ap-5f, 0x1.02040ap-8f};
    for(size_t i = 0; i < expectedScales.size(); ++i)
    {
        EXPECT_EQ(gpuScale.getHostValue(static_cast<int64_t>(i / 3), static_cast<int64_t>(i % 3)),
                  expectedScales[i]);
    }
}

TEST(TestGpuFpReferenceBlockScale, DequantizeMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> cpuX({1, 5, 7});
    Tensor<float> cpuScale({1, 3, 4});
    Tensor<float> cpuY({1, 5, 7});
    Tensor<float> gpuX({1, 5, 7});
    Tensor<float> gpuScale({1, 3, 4});
    Tensor<float> gpuY({1, 5, 7});

    std::vector<float> values(35);
    for(size_t i = 0; i < values.size(); ++i)
    {
        values[i] = static_cast<float>(i) - 11.5f;
    }
    cpuX.fillWithData(values.data(), values.size() * sizeof(float));
    gpuX.fillWithData(values.data(), values.size() * sizeof(float));
    const std::vector<float> scales{
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    cpuScale.fillWithData(scales.data(), scales.size() * sizeof(float));
    gpuScale.fillWithData(scales.data(), scales.size() * sizeof(float));
    CpuFpReferenceBlockScaleDequantize::dequantize(cpuX, cpuScale, cpuY, {2, 2}, false);
    gpuX.memory().hostData();
    gpuScale.memory().hostData();
    GpuFpReferenceBlockScale::dequantize(gpuX, gpuScale, gpuY, {2, 2}, false);
    gpuY.memory().hostData();

    for(int64_t row = 0; row < 5; ++row)
    {
        for(int64_t column = 0; column < 7; ++column)
        {
            EXPECT_FLOAT_EQ(gpuY.getHostValue(0, row, column), cpuY.getHostValue(0, row, column));
        }
    }
}

TEST(TestGpuFpReferenceBlockScale, QuantizeBlockSizeOneHasExpectedValues)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2});
    Tensor<int8_t> y({2});
    Tensor<float> scale({2});
    const std::vector<float> values{127.0f, -254.0f};
    x.fillWithData(values.data(), values.size() * sizeof(float));

    GpuFpReferenceBlockScale::quantize(x, y, scale, 1, 0);
    y.memory().hostData();
    scale.memory().hostData();

    EXPECT_EQ(y.getHostValue(0), 127);
    EXPECT_EQ(y.getHostValue(1), -127);
    EXPECT_EQ(scale.getHostValue(0), 1.0f);
    EXPECT_EQ(scale.getHostValue(1), 2.0f);
}

TEST(TestGpuFpReferenceBlockScale, QuantizeRejectsNonFiniteInput)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2});
    Tensor<int8_t> y({2});
    Tensor<float> scale({1});
    const std::vector<float> values{1.0f, std::numeric_limits<float>::quiet_NaN()};
    x.fillWithData(values.data(), values.size() * sizeof(float));

    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, scale, 2, 0), std::runtime_error);
}

TEST(TestGpuFpReferenceBlockScale, QuantizeNonLastAxisWithPermutedStridesMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<int64_t> dims{2, 3, 4};
    const std::vector<int64_t> scaleDims{2, 2, 4};
    Tensor<float> cpuX(dims, {12, 1, 3});
    Tensor<int8_t> cpuY(dims, {1, 8, 2});
    Tensor<float> cpuScale(scaleDims, {8, 1, 2});
    Tensor<float> gpuX(dims, {12, 1, 3});
    Tensor<int8_t> gpuY(dims, {1, 8, 2});
    Tensor<float> gpuScale(scaleDims, {8, 1, 2});

    for(int64_t batch = 0; batch < dims[0]; ++batch)
    {
        for(int64_t channel = 0; channel < dims[1]; ++channel)
        {
            for(int64_t column = 0; column < dims[2]; ++column)
            {
                const auto value = static_cast<float>(batch * 20 + channel * 5 + column - 12);
                cpuX.setHostValue(value, batch, channel, column);
                gpuX.setHostValue(value, batch, channel, column);
            }
        }
    }

    CpuFpReferenceBlockScaleQuantize::quantize(cpuX, cpuY, cpuScale, 2, 1);
    GpuFpReferenceBlockScale::quantize(gpuX, gpuY, gpuScale, 2, 1);
    gpuY.memory().hostData();
    gpuScale.memory().hostData();

    for(int64_t batch = 0; batch < dims[0]; ++batch)
    {
        for(int64_t channel = 0; channel < dims[1]; ++channel)
        {
            for(int64_t column = 0; column < dims[2]; ++column)
            {
                EXPECT_EQ(gpuY.getHostValue(batch, channel, column),
                          cpuY.getHostValue(batch, channel, column));
            }
        }
        for(int64_t block = 0; block < scaleDims[1]; ++block)
        {
            for(int64_t column = 0; column < scaleDims[2]; ++column)
            {
                EXPECT_EQ(gpuScale.getHostValue(batch, block, column),
                          cpuScale.getHostValue(batch, block, column));
            }
        }
    }
}

TEST(TestGpuFpReferenceBlockScale, DequantizeNegativeScaleHasExpectedValue)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> cpuX({1});
    Tensor<float> cpuScale({1});
    Tensor<float> cpuY({1});
    Tensor<float> gpuX({1});
    Tensor<float> gpuScale({1});
    Tensor<float> gpuY({1});
    cpuX.setHostValue(3.0f, 0);
    cpuScale.setHostValue(2.0f, 0);
    gpuX.setHostValue(3.0f, 0);
    gpuScale.setHostValue(2.0f, 0);

    CpuFpReferenceBlockScaleDequantize::dequantize(cpuX, cpuScale, cpuY, {1}, true);
    GpuFpReferenceBlockScale::dequantize(gpuX, gpuScale, gpuY, {1}, true);
    gpuY.memory().hostData();

    EXPECT_EQ(gpuY.getHostValue(0), 0.75f);
    EXPECT_EQ(gpuY.getHostValue(0), cpuY.getHostValue(0));
}

template <typename QuantizedType, typename RealType = float, typename ScaleType = fp8_e8m0>
static void runBlockScaleRoundTrip()
{
    Tensor<RealType> cpuX({1, 8});
    Tensor<QuantizedType> cpuQuantized({1, 8});
    Tensor<ScaleType> cpuScale({1, 2});
    Tensor<RealType> cpuDequantized({1, 8});
    Tensor<RealType> gpuX({1, 8});
    Tensor<QuantizedType> gpuQuantized({1, 8});
    Tensor<ScaleType> gpuScale({1, 2});
    Tensor<RealType> gpuDequantized({1, 8});

    const std::vector<float> values{-8.0f, -3.0f, -1.0f, 0.0f, 0.5f, 2.0f, 5.0f, 9.0f};
    for(int64_t column = 0; column < 8; ++column)
    {
        const auto value = static_cast<RealType>(values[static_cast<size_t>(column)]);
        cpuX.setHostValue(value, 0, column);
        gpuX.setHostValue(value, 0, column);
    }
    CpuFpReferenceBlockScaleQuantize::quantize(cpuX, cpuQuantized, cpuScale, 4, 1);
    gpuX.memory().hostData();
    GpuFpReferenceBlockScale::quantize(gpuX, gpuQuantized, gpuScale, 4, 1);
    gpuQuantized.memory().hostData();
    gpuScale.memory().hostData();

    for(int64_t column = 0; column < 8; ++column)
    {
        EXPECT_EQ(static_cast<float>(gpuQuantized.getHostValue(0, column)),
                  static_cast<float>(cpuQuantized.getHostValue(0, column)));
    }
    for(int64_t block = 0; block < 2; ++block)
    {
        EXPECT_EQ(static_cast<float>(gpuScale.getHostValue(0, block)),
                  static_cast<float>(cpuScale.getHostValue(0, block)));
    }

    CpuFpReferenceBlockScaleDequantize::dequantize(
        cpuQuantized, cpuScale, cpuDequantized, {4}, false);
    GpuFpReferenceBlockScale::dequantize(gpuQuantized, gpuScale, gpuDequantized, {4}, false);
    gpuDequantized.memory().hostData();
    for(int64_t column = 0; column < 8; ++column)
    {
        EXPECT_FLOAT_EQ(static_cast<float>(gpuDequantized.getHostValue(0, column)),
                        static_cast<float>(cpuDequantized.getHostValue(0, column)));
    }
}

TEST(TestGpuFpReferenceBlockScale, CompactE8M0RoundTripsMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    runBlockScaleRoundTrip<fp4_e2m1>();
    runBlockScaleRoundTrip<fp6_e2m3>();
    runBlockScaleRoundTrip<fp6_e3m2>();
    runBlockScaleRoundTrip<fp8_e4m3>();
    runBlockScaleRoundTrip<fp8_e5m2>();
}

TEST(TestGpuFpReferenceBlockScaleFp16, RoundTripMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    runBlockScaleRoundTrip<half, half, float>();
}

TEST(TestGpuFpReferenceBlockScaleBfp16, RoundTripMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    runBlockScaleRoundTrip<bfloat16, bfloat16, float>();
}

TEST(TestGpuFpReferenceBlockScaleFp16, CompactE8M0RoundTripMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    runBlockScaleRoundTrip<fp4_e2m1, half>();
}

TEST(TestGpuFpReferenceBlockScaleBfp16, CompactE8M0RoundTripMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    runBlockScaleRoundTrip<fp4_e2m1, bfloat16>();
}

TEST(TestGpuFpReferenceBlockScale, DequantizeWithPermutedOutputStridesMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    Tensor<float> x({2, 3, 5}, {15, 5, 1});
    Tensor<float> scale({2, 2, 3}, {1, 6, 2});
    Tensor<float> cpuY({2, 3, 5}, {1, 10, 2});
    Tensor<float> gpuY({2, 3, 5}, {1, 10, 2});
    for(int64_t batch = 0; batch < 2; ++batch)
    {
        for(int64_t row = 0; row < 3; ++row)
        {
            for(int64_t column = 0; column < 5; ++column)
            {
                x.setHostValue(
                    static_cast<float>(batch * 15 + row * 5 + column - 12), batch, row, column);
            }
        }
        for(int64_t row = 0; row < 2; ++row)
        {
            for(int64_t column = 0; column < 3; ++column)
            {
                scale.setHostValue(
                    static_cast<float>(batch * 6 + row * 3 + column + 1), batch, row, column);
            }
        }
    }
    CpuFpReferenceBlockScaleDequantize::dequantize(x, scale, cpuY, {2, 2});
    GpuFpReferenceBlockScale::dequantize(x, scale, gpuY, {2, 2});
    gpuY.memory().hostData();
    for(int64_t batch = 0; batch < 2; ++batch)
    {
        for(int64_t row = 0; row < 3; ++row)
        {
            for(int64_t column = 0; column < 5; ++column)
            {
                EXPECT_FLOAT_EQ(gpuY.getHostValue(batch, row, column),
                                cpuY.getHostValue(batch, row, column));
            }
        }
    }
}

TEST(TestGpuFpReferenceBlockScale, InvalidQuantizeArgumentsThrow)
{
    using hipdnn_gpu_ref::ShallowGpuTensor;
    ShallowGpuTensor<float> x(nullptr, {2, 3, 5}, {15, 5, 1});
    ShallowGpuTensor<float> y(nullptr, {2, 3, 5}, {15, 5, 1});
    ShallowGpuTensor<float> scale(nullptr, {2, 3, 3}, {9, 3, 1});
    for(const auto blockSize : {0, -1})
    {
        EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, scale, blockSize),
                     std::invalid_argument);
    }
    for(const int64_t axis : {-1, 3})
    {
        EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, scale, 2, axis),
                     std::invalid_argument);
    }
    ShallowGpuTensor<float> wrongDims(nullptr, {2, 3, 4}, {12, 4, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, wrongDims, scale, 2), std::invalid_argument);
    ShallowGpuTensor<float> wrongRank(nullptr, {2, 3}, {3, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, wrongRank, 2), std::invalid_argument);
    ShallowGpuTensor<float> wrongScale(nullptr, {2, 3, 2}, {6, 2, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, wrongScale, 2), std::invalid_argument);
    ShallowGpuTensor<float> wrongStrides(nullptr, {2, 3, 5}, {15, 5, 1, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(wrongStrides, y, scale, 2),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, wrongStrides, scale, 2),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceBlockScale::quantize(x, y, wrongStrides, 2), std::invalid_argument);
}

TEST(TestGpuFpReferenceBlockScale, InvalidDequantizeArgumentsThrow)
{
    using hipdnn_gpu_ref::ShallowGpuTensor;
    ShallowGpuTensor<float> x(nullptr, {2, 3, 5}, {15, 5, 1});
    ShallowGpuTensor<float> y(nullptr, {2, 3, 5}, {15, 5, 1});
    ShallowGpuTensor<float> scale(nullptr, {2, 2, 3}, {6, 3, 1});
    for(const auto& blockSize :
        std::vector<std::vector<int32_t>>{{}, {0, 2}, {-1, 2}, {1, 1, 2, 2}})
    {
        EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, scale, y, blockSize),
                     std::invalid_argument);
    }
    ShallowGpuTensor<float> wrongDims(nullptr, {2, 3, 4}, {12, 4, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, scale, wrongDims, {2, 2}),
                 std::invalid_argument);
    ShallowGpuTensor<float> wrongRank(nullptr, {2, 3}, {3, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, wrongRank, y, {2, 2}),
                 std::invalid_argument);
    ShallowGpuTensor<float> wrongScale(nullptr, {2, 2, 2}, {4, 2, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, wrongScale, y, {2, 2}),
                 std::invalid_argument);
    ShallowGpuTensor<float> wrongStrides(nullptr, {2, 3, 5}, {15, 5, 1, 1});
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(wrongStrides, scale, y, {2, 2}),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, wrongStrides, y, {2, 2}),
                 std::invalid_argument);
    EXPECT_THROW(GpuFpReferenceBlockScale::dequantize(x, scale, wrongStrides, {2, 2}),
                 std::invalid_argument);
    // Padded scale (> ceil) must be accepted without throwing.
    EXPECT_FALSE(GpuFpReferenceBlockScale::checkDequantize({2, 3, 5}, {2, 3, 5}, {2, 4, 5}, {2, 2})
                     .has_value());
}

TEST(TestGpuFpReferenceBlockScale, ExhaustiveSubByteAndScaleCodecsMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_test_sdk::utilities::nativeTypeToDataType;

    // 1. Exhaustive decode check for all 16 FP4_E2M1 codes and all 64 FP6_E2M3 / FP6_E3M2 codes.
    const auto checkDecodeCodes = [](auto tag, int codeCount) {
        using SubByteT = decltype(tag);
        const std::vector<int64_t> dims{codeCount};
        const std::vector<int64_t> strides{1};
        Tensor<SubByteT> cpuX(dims, strides);
        Tensor<SubByteT> gpuX(dims, strides);
        Tensor<fp8_e8m0> cpuScale(dims, strides);
        Tensor<fp8_e8m0> gpuScale(dims, strides);
        Tensor<float> cpuY(dims, strides);
        Tensor<float> gpuY(dims, strides);

        for(int code = 0; code < codeCount; ++code)
        {
            const auto val = SubByteT::from_bits(static_cast<uint8_t>(code));
            cpuX.setHostValue(val, code);
            gpuX.setHostValue(val, code);
            cpuScale.setHostValue(fp8_e8m0::from_bits(127), code);
            gpuScale.setHostValue(fp8_e8m0::from_bits(127), code);
        }

        CpuFpReferenceBlockScaleDequantize::dequantize(cpuX, cpuScale, cpuY, {1}, false);
        gpuX.memory().hostData();
        gpuScale.memory().hostData();
        GpuFpReferenceBlockScale::dequantize(gpuX, gpuScale, gpuY, {1}, false);
        gpuY.memory().hostData();

        for(int code = 0; code < codeCount; ++code)
        {
            const float expected = cpuY.getHostValue(code);
            const float actual = gpuY.getHostValue(code);
            EXPECT_EQ(std::signbit(actual), std::signbit(expected)) << "code=" << code;
            EXPECT_FLOAT_EQ(actual, expected) << "code=" << code;
        }
    };

    checkDecodeCodes(fp4_e2m1{}, 16);
    checkDecodeCodes(fp6_e2m3{}, 64);
    checkDecodeCodes(fp6_e3m2{}, 64);

    // 2. Exhaustive E8M0 scale decode across all 255 finite codes (0..254) and NaN (255).
    {
        const std::vector<int64_t> dims{256};
        const std::vector<int64_t> strides{1};
        Tensor<float> cpuX(dims, strides);
        Tensor<float> gpuX(dims, strides);
        Tensor<fp8_e8m0> cpuScale(dims, strides);
        Tensor<fp8_e8m0> gpuScale(dims, strides);
        Tensor<float> cpuY(dims, strides);
        Tensor<float> gpuY(dims, strides);

        cpuX.fillWithValue(1.0f);
        gpuX.fillWithValue(1.0f);
        for(int code = 0; code < 256; ++code)
        {
            const auto s = fp8_e8m0::from_bits(static_cast<uint8_t>(code));
            cpuScale.setHostValue(s, code);
            gpuScale.setHostValue(s, code);
        }

        CpuFpReferenceBlockScaleDequantize::dequantize(cpuX, cpuScale, cpuY, {1}, false);
        gpuX.memory().hostData();
        gpuScale.memory().hostData();
        GpuFpReferenceBlockScale::dequantize(gpuX, gpuScale, gpuY, {1}, false);
        gpuY.memory().hostData();

        for(int code = 0; code < 256; ++code)
        {
            const float expected = cpuY.getHostValue(code);
            const float actual = gpuY.getHostValue(code);
            if(code == 255)
            {
                EXPECT_TRUE(std::isnan(actual));
            }
            else
            {
                EXPECT_FLOAT_EQ(actual, expected) << "e8m0 code=" << code;
            }
        }
    }

    // 3. Encoding rounding-boundary and ties-to-even parity via quantize(blockSize=1) and
    //    E8M0 roundScaleUp boundaries.
    const std::vector<float> encodeProbes{-100.0f, -28.0f, -7.5f, -6.0f, -5.0f, -3.5f, -1.75f,
                                          -0.75f,  -0.25f, -0.0f, 0.0f,  0.25f, 0.75f, 1.75f,
                                          3.5f,    5.0f,   6.0f,  7.5f,  28.0f, 100.0f};
    const auto checkEncodeProbes = [&](auto tag) {
        using SubByteT = decltype(tag);
        const int64_t n = static_cast<int64_t>(encodeProbes.size());
        Tensor<float> cpuX({n});
        Tensor<float> gpuX({n});
        Tensor<SubByteT> cpuY({n});
        Tensor<SubByteT> gpuY({n});
        Tensor<fp8_e8m0> cpuScale({n / 2});
        Tensor<fp8_e8m0> gpuScale({n / 2});

        cpuX.fillWithData(encodeProbes.data(), encodeProbes.size() * sizeof(float));
        gpuX.fillWithData(encodeProbes.data(), encodeProbes.size() * sizeof(float));

        // Block size 2 exercises both E8M0 roundScaleUp and RNE sub-byte encoding.
        CpuFpReferenceBlockScaleQuantize::quantize(cpuX, cpuY, cpuScale, 2, 0);
        gpuX.memory().hostData();
        GpuFpReferenceBlockScale::quantize(gpuX, gpuY, gpuScale, 2, 0);
        gpuY.memory().hostData();
        gpuScale.memory().hostData();

        for(int64_t i = 0; i < n; ++i)
        {
            EXPECT_EQ(gpuY.getHostValue(i).data, cpuY.getHostValue(i).data)
                << "i=" << i << " type="
                << hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(
                       nativeTypeToDataType<SubByteT>());
        }
        for(int64_t s = 0; s < n / 2; ++s)
        {
            EXPECT_EQ(gpuScale.getHostValue(s).data, cpuScale.getHostValue(s).data) << "s=" << s;
        }
    };

    checkEncodeProbes(fp4_e2m1{});
    checkEncodeProbes(fp6_e2m3{});
    checkEncodeProbes(fp6_e3m2{});
}

TEST(TestGpuFpReferenceBlockScale, PackedSubByteQuantizeAndDequantizeMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_data_sdk::utilities::PackedFp4Tensor;
    using hipdnn_data_sdk::utilities::PackedFp6Tensor;
    using hipdnn_test_sdk::utilities::nativeTypeToDataType;

    const auto runPacked = [](auto tag,
                              const std::vector<int64_t>& dims,
                              const std::vector<int64_t>& strides,
                              int32_t blockSize,
                              int64_t axis,
                              size_t bitsPerElem) {
        using SubByteT = decltype(tag);
        using PackedT = std::conditional_t<std::is_same_v<SubByteT, fp4_e2m1>,
                                           PackedFp4Tensor,
                                           PackedFp6Tensor<SubByteT>>;

        std::vector<int64_t> scaleDims = dims;
        scaleDims[static_cast<size_t>(axis)]
            = (dims[static_cast<size_t>(axis)] + blockSize - 1) / blockSize;
        const auto scaleStrides = hipdnn_data_sdk::utilities::generateStrides(scaleDims);

        Tensor<float> cpuX(dims, strides);
        Tensor<float> gpuX(dims, strides);
        cpuX.fillWithRandomValues(-6.0f, 6.0f, 91);
        gpuX.fillWithRandomValues(-6.0f, 6.0f, 91);

        Tensor<SubByteT> cpuQ(dims, strides);
        PackedT gpuQ(dims, strides);
        // Pre-fill packed buffer with 0xFF sentinel to verify unused high bits in the final
        // byte are cleared by BlockScalePackSubByteRef.
        const size_t totalElem = gpuQ.elementCount();
        const size_t packedByteCount = (totalElem * bitsPerElem + 7) / 8;
        std::vector<uint8_t> sentinel(packedByteCount, 0xFFu);
        gpuQ.fillWithData(sentinel.data(), sentinel.size());

        Tensor<fp8_e8m0> cpuScale(scaleDims, scaleStrides);
        Tensor<fp8_e8m0> gpuScale(scaleDims, scaleStrides);

        CpuFpReferenceBlockScaleQuantize::quantize(cpuX, cpuQ, cpuScale, blockSize, axis);
        GpuFpReferenceBlockScale::quantize(nativeTypeToDataType<float>(),
                                           nativeTypeToDataType<SubByteT>(),
                                           nativeTypeToDataType<fp8_e8m0>(),
                                           nativeTypeToDataType<float>(),
                                           gpuX.rawDeviceData(),
                                           gpuQ.rawDeviceData(),
                                           gpuScale.rawDeviceData(),
                                           dims,
                                           dims,
                                           scaleDims,
                                           strides,
                                           strides,
                                           scaleStrides,
                                           blockSize,
                                           axis,
                                           /*packedSubByte=*/true);
        gpuQ.markDeviceModified();
        gpuScale.markDeviceModified();

        const auto unusedBits
            = static_cast<unsigned>((packedByteCount * 8) - (totalElem * bitsPerElem));
        if(unusedBits > 0)
        {
            const auto* packedHost = static_cast<const uint8_t*>(gpuQ.rawHostData());
            const uint8_t lastByte = packedHost[packedByteCount - 1];
            const auto usedBits = 8u - unusedBits;
            EXPECT_EQ(static_cast<unsigned>(lastByte) >> usedBits, 0u)
                << "unused high bits in final byte were not zeroed";
        }

        Tensor<float> cpuDeq(dims, strides);
        Tensor<float> gpuDeq(dims, strides);
        std::vector<int32_t> deqBlockSize(dims.size(), 1);
        deqBlockSize[static_cast<size_t>(axis)] = blockSize;
        CpuFpReferenceBlockScaleDequantize::dequantize(cpuQ, cpuScale, cpuDeq, deqBlockSize, false);
        GpuFpReferenceBlockScale::dequantize(nativeTypeToDataType<SubByteT>(),
                                             nativeTypeToDataType<fp8_e8m0>(),
                                             nativeTypeToDataType<float>(),
                                             nativeTypeToDataType<float>(),
                                             gpuQ.rawDeviceData(),
                                             gpuScale.rawDeviceData(),
                                             gpuDeq.rawDeviceData(),
                                             dims,
                                             scaleDims,
                                             dims,
                                             strides,
                                             scaleStrides,
                                             strides,
                                             deqBlockSize,
                                             false,
                                             /*packedSubByte=*/true);
        gpuDeq.markDeviceModified();
        gpuDeq.memory().hostData();

        const auto* cpuOut = static_cast<const float*>(cpuDeq.rawHostData());
        const auto* gpuOut = static_cast<const float*>(gpuDeq.rawHostData());
        for(size_t i = 0; i < totalElem; ++i)
        {
            EXPECT_FLOAT_EQ(gpuOut[i], cpuOut[i]) << "i=" << i;
        }
    };

    // Odd element counts and non-last axis with column-major dense strides.
    for(const auto& dims : std::vector<std::vector<int64_t>>{{1, 5}, {1, 7}, {1, 13}, {1, 33}})
    {
        const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
        runPacked(fp4_e2m1{}, dims, strides, 2, 1, 4);
        runPacked(fp6_e2m3{}, dims, strides, 2, 1, 6);
        runPacked(fp6_e3m2{}, dims, strides, 2, 1, 6);
    }

    // Column-major strides {1, 5} with non-last axis=0.
    runPacked(fp4_e2m1{}, {5, 3}, {1, 5}, 2, 0, 4);
    runPacked(fp6_e2m3{}, {5, 3}, {1, 5}, 2, 0, 6);
    runPacked(fp6_e3m2{}, {5, 3}, {1, 5}, 2, 0, 6);
}

TEST(TestGpuFpReferenceBlockScale, DequantizePaddedScaleMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> x({2, 3, 5});
    x.fillWithRandomValues(-2.0f, 2.0f, 17);
    Tensor<float> scale({2, 4, 5});
    scale.fillWithValue(999.0f);
    for(int64_t b = 0; b < 2; ++b)
    {
        for(int64_t r = 0; r < 2; ++r)
        {
            for(int64_t c = 0; c < 3; ++c)
            {
                scale.setHostValue(static_cast<float>(b * 6 + r * 3 + c + 1), b, r, c);
            }
        }
    }
    Tensor<float> cpuY({2, 3, 5});
    Tensor<float> gpuY({2, 3, 5});

    CpuFpReferenceBlockScaleDequantize::dequantize(x, scale, cpuY, {2, 2}, false);
    x.memory().hostData();
    scale.memory().hostData();
    GpuFpReferenceBlockScale::dequantize(x, scale, gpuY, {2, 2}, false);
    gpuY.memory().hostData();

    for(int64_t b = 0; b < 2; ++b)
    {
        for(int64_t r = 0; r < 3; ++r)
        {
            for(int64_t c = 0; c < 5; ++c)
            {
                EXPECT_FLOAT_EQ(gpuY.getHostValue(b, r, c), cpuY.getHostValue(b, r, c));
            }
        }
    }
}

TEST(TestGpuFpReferenceBlockScale, RankSixAndRankNineMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    const auto runHighRank = [](const std::vector<int64_t>& dims) {
        std::vector<int64_t> scaleDims = dims;
        scaleDims.back() = (dims.back() + 1) / 2;

        Tensor<float> cpuX(dims);
        Tensor<float> gpuX(dims);
        cpuX.fillWithRandomValues(-3.0f, 3.0f, 55);
        gpuX.fillWithRandomValues(-3.0f, 3.0f, 55);

        Tensor<int8_t> cpuQ(dims);
        Tensor<int8_t> gpuQ(dims);
        Tensor<float> cpuScale(scaleDims);
        Tensor<float> gpuScale(scaleDims);

        CpuFpReferenceBlockScaleQuantize::quantize(
            cpuX, cpuQ, cpuScale, 2, static_cast<int64_t>(dims.size()) - 1);
        gpuX.memory().hostData();
        GpuFpReferenceBlockScale::quantize(
            gpuX, gpuQ, gpuScale, 2, static_cast<int64_t>(dims.size()) - 1);
        gpuQ.memory().hostData();
        gpuScale.memory().hostData();

        const size_t total = cpuX.elementCount();
        const auto* cpuQBuf = static_cast<const int8_t*>(cpuQ.rawHostData());
        const auto* gpuQBuf = static_cast<const int8_t*>(gpuQ.rawHostData());
        for(size_t i = 0; i < total; ++i)
        {
            EXPECT_EQ(gpuQBuf[i], cpuQBuf[i]);
        }

        Tensor<float> cpuDeq(dims);
        Tensor<float> gpuDeq(dims);
        CpuFpReferenceBlockScaleDequantize::dequantize(cpuQ, cpuScale, cpuDeq, {2}, false);
        GpuFpReferenceBlockScale::dequantize(gpuQ, gpuScale, gpuDeq, {2}, false);
        gpuDeq.memory().hostData();

        const auto* cpuDeqBuf = static_cast<const float*>(cpuDeq.rawHostData());
        const auto* gpuDeqBuf = static_cast<const float*>(gpuDeq.rawHostData());
        for(size_t i = 0; i < total; ++i)
        {
            EXPECT_FLOAT_EQ(gpuDeqBuf[i], cpuDeqBuf[i]);
        }
    };

    runHighRank({1, 2, 1, 2, 3, 4}); // rank 6
    runHighRank({1, 2, 1, 1, 2, 1, 2, 3, 4}); // rank 9 (> 8 ext metadata)
}

TEST(TestGpuFpReferenceBlockScale, RankFourAndRankFiveMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    for(const auto& dims : std::vector<std::vector<int64_t>>{{2, 2, 3, 4}, {1, 2, 2, 3, 4}})
    {
        std::vector<int64_t> scaleDims = dims;
        scaleDims.back() = (dims.back() + 1) / 2;

        Tensor<float> cpuX(dims);
        Tensor<float> gpuX(dims);
        cpuX.fillWithRandomValues(-3.0f, 3.0f, 61);
        gpuX.fillWithRandomValues(-3.0f, 3.0f, 61);

        Tensor<int8_t> cpuQ(dims);
        Tensor<int8_t> gpuQ(dims);
        Tensor<float> cpuScale(scaleDims);
        Tensor<float> gpuScale(scaleDims);

        CpuFpReferenceBlockScaleQuantize::quantize(
            cpuX, cpuQ, cpuScale, 2, static_cast<int64_t>(dims.size()) - 1);
        gpuX.memory().hostData();
        GpuFpReferenceBlockScale::quantize(
            gpuX, gpuQ, gpuScale, 2, static_cast<int64_t>(dims.size()) - 1);
        gpuQ.memory().hostData();
        gpuScale.memory().hostData();

        const size_t total = cpuX.elementCount();
        const auto* cpuQBuf = static_cast<const int8_t*>(cpuQ.rawHostData());
        const auto* gpuQBuf = static_cast<const int8_t*>(gpuQ.rawHostData());
        for(size_t i = 0; i < total; ++i)
        {
            EXPECT_EQ(gpuQBuf[i], cpuQBuf[i]);
        }

        Tensor<float> cpuDeq(dims);
        Tensor<float> gpuDeq(dims);
        CpuFpReferenceBlockScaleDequantize::dequantize(cpuQ, cpuScale, cpuDeq, {2}, false);
        GpuFpReferenceBlockScale::dequantize(gpuQ, gpuScale, gpuDeq, {2}, false);
        gpuDeq.memory().hostData();

        const auto* cpuDeqBuf = static_cast<const float*>(cpuDeq.rawHostData());
        const auto* gpuDeqBuf = static_cast<const float*>(gpuDeq.rawHostData());
        for(size_t i = 0; i < total; ++i)
        {
            EXPECT_FLOAT_EQ(gpuDeqBuf[i], cpuDeqBuf[i]);
        }
    }
}
