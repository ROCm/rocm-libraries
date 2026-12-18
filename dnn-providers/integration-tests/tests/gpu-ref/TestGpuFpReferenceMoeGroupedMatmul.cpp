// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn-gpu-ref/GpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmulBwd.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;
using HalfType = hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::fp8_e4m3;
using hipdnn_data_sdk::types::fp8_e4m3_fnuz;
using hipdnn_data_sdk::types::fp8_e5m2;
using hipdnn_data_sdk::types::fp8_e5m2_fnuz;
using Mode = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode;

namespace
{

template <typename T>
void setInt32Values(Tensor<T>& tensor, const std::vector<int32_t>& values)
{
    auto* data = tensor.memory().hostData();
    ASSERT_EQ(static_cast<size_t>(tensor.elementCount()), values.size());
    for(size_t i = 0; i < values.size(); ++i)
    {
        data[i] = values[i];
    }
}

template <typename T>
void setFloatValues(Tensor<T>& tensor, const std::vector<float>& values)
{
    auto* data = tensor.memory().hostData();
    ASSERT_EQ(static_cast<size_t>(tensor.elementCount()), values.size());
    for(size_t i = 0; i < values.size(); ++i)
    {
        data[i] = static_cast<T>(values[i]);
    }
}

template <typename Callable>
void expectRejectedWith(Callable&& call, const std::string& needle)
{
    try
    {
        call();
        ADD_FAILURE() << "expected std::runtime_error containing \"" << needle << "\"";
    }
    catch(const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
    }
}

template <typename TokenType,
          typename WeightType,
          typename OutputType,
          typename ComputeType = float>
void runFwdParity(Tensor<TokenType>& token,
                  Tensor<WeightType>& weight,
                  Tensor<int32_t>& firstTokenOffset,
                  Tensor<OutputType>& outputGpu,
                  Tensor<OutputType>& outputCpu,
                  Mode mode,
                  int32_t topK,
                  float tolerance,
                  Tensor<int32_t>* tokenIndex = nullptr,
                  Tensor<int32_t>* tokenKs = nullptr,
                  float rtol = 0.0f)
{
    token.memory().hostData();
    weight.memory().hostData();
    firstTokenOffset.memory().hostData();
    if(tokenIndex != nullptr)
    {
        tokenIndex->memory().hostData();
    }
    if(tokenKs != nullptr)
    {
        tokenKs->memory().hostData();
    }

    GpuFpReferenceMoeGroupedMatmul::forward<TokenType, WeightType, OutputType, ComputeType>(
        token, weight, firstTokenOffset, outputGpu, mode, topK, tokenIndex, tokenKs);
    outputGpu.markDeviceModified();

    CpuFpReferenceMoeGroupedMatmul::forward<TokenType, WeightType, OutputType, ComputeType>(
        token, weight, firstTokenOffset, outputCpu, mode, topK, tokenIndex, tokenKs);
    outputCpu.markHostModified();

    outputGpu.memory().hostData();
    const CpuFpReferenceValidation<OutputType> validator(tolerance, rtol);
    ASSERT_TRUE(validator.allClose(outputCpu, outputGpu));
}

template <typename DoutputType,
          typename TokenType,
          typename DweightType,
          typename ComputeType = float>
void runBwdParity(Tensor<DoutputType>& doutput,
                  Tensor<TokenType>& token,
                  Tensor<int32_t>& firstTokenOffset,
                  Tensor<DweightType>& dweightGpu,
                  Tensor<DweightType>& dweightCpu,
                  float tolerance,
                  float rtol = 0.0f)
{
    doutput.memory().hostData();
    token.memory().hostData();
    firstTokenOffset.memory().hostData();

    GpuFpReferenceMoeGroupedMatmul::backward<DoutputType, TokenType, DweightType, ComputeType>(
        doutput, token, firstTokenOffset, dweightGpu);
    dweightGpu.markDeviceModified();

    CpuFpReferenceMoeGroupedMatmulBwd::backward<DoutputType, TokenType, DweightType, ComputeType>(
        doutput, token, firstTokenOffset, dweightCpu);
    dweightCpu.markHostModified();

    dweightGpu.memory().hostData();
    const CpuFpReferenceValidation<DweightType> validator(tolerance, rtol);
    ASSERT_TRUE(validator.allClose(dweightCpu, dweightGpu));
}

} // namespace

// --- Forward FP32 (MatchesCpuRef registered in quick tier) ---

TEST(TestGpuMoeGroupedMatmulFwdRef, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 5;
    constexpr int64_t N = 7;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});

    runFwdParity(
        token, weight, offsets, outputGpu, outputCpu, Mode::NONE, 0, matmul::getTolerance<float>());
}

TEST(TestGpuMoeGroupedMatmulFwdRef, GatherMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 3;
    constexpr int64_t K = 7;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 8;
    constexpr int64_t ROUTED_ROWS = 10;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<int32_t> tokenIndex({1, ROUTED_ROWS, 1});
    Tensor<float> outputGpu({1, ROUTED_ROWS, N});
    Tensor<float> outputCpu({1, ROUTED_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 3, 7});
    setInt32Values(tokenIndex, {7, 0, 5, 2, 2, 6, 1, 4, 3, 0});

    runFwdParity(token,
                 weight,
                 offsets,
                 outputGpu,
                 outputCpu,
                 Mode::GATHER,
                 0,
                 matmul::getTolerance<float>(),
                 &tokenIndex);
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ScatterTopKOneMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 3;
    constexpr int64_t K = 5;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<int32_t> tokenIndex({1, TOKEN_ROWS, 1});
    Tensor<int32_t> tokenKs({1, TOKEN_ROWS, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2, 4});
    setInt32Values(tokenIndex, {5, 3, 1, 4, 0, 2});
    setInt32Values(tokenKs, {0, 0, 0, 0, 0, 0});

    runFwdParity(token,
                 weight,
                 offsets,
                 outputGpu,
                 outputCpu,
                 Mode::SCATTER,
                 1,
                 matmul::getTolerance<float>(),
                 &tokenIndex,
                 &tokenKs);
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ScatterTopKTwoMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 4;
    constexpr int64_t K = 7;
    constexpr int64_t N = 9;
    constexpr int64_t TOKEN_ROWS = 8;
    constexpr int32_t TOP_K = 2;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<int32_t> tokenIndex({1, TOKEN_ROWS, 1});
    Tensor<int32_t> tokenKs({1, TOKEN_ROWS, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2, 5, 6});
    setInt32Values(tokenIndex, {3, 1, 0, 2, 3, 0, 1, 2});
    setInt32Values(tokenKs, {1, 0, 1, 0, 0, 0, 1, 1});

    runFwdParity(token,
                 weight,
                 offsets,
                 outputGpu,
                 outputCpu,
                 Mode::SCATTER,
                 TOP_K,
                 matmul::getTolerance<float>(),
                 &tokenIndex,
                 &tokenKs);
}

TEST(TestGpuMoeGroupedMatmulFwdRef, MultiBatchAndEmptyGroupsMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 3;
    constexpr int64_t BATCH = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 8;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({BATCH * EXPERTS, 1, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 0, 2, 2, 5, 5});

    runFwdParity(
        token, weight, offsets, outputGpu, outputCpu, Mode::NONE, 0, matmul::getTolerance<float>());
}

TEST(TestGpuMoeGroupedMatmulFwdRef, UnroutedRowsAreZeroFilled)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    // Rows 0 and 1 are before FirstTokenOffset[0], so they remain unrouted.
    setInt32Values(offsets, {2, 4});
    outputGpu.fillWithValue(999.0f);
    outputCpu.fillWithValue(999.0f);

    runFwdParity(
        token, weight, offsets, outputGpu, outputCpu, Mode::NONE, 0, matmul::getTolerance<float>());

    outputGpu.memory().hostData();
    for(int64_t r = 0; r < 2; ++r)
    {
        for(int64_t n = 0; n < N; ++n)
        {
            EXPECT_FLOAT_EQ(outputGpu.getHostValue({0, r, n}), 0.0f);
        }
    }
}

TEST(TestGpuMoeGroupedMatmulFwdRef, RowMajorAndColumnMajorWeightsMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 2});
    setFloatValues(token, {1.0f, 10.0f, 2.0f, 20.0f});
    Tensor<int32_t> offsets({1, 1, 1});
    setInt32Values(offsets, {0});

    Tensor<float> rowMajorWeight({1, 2, 2}, {4, 2, 1});
    setFloatValues(rowMajorWeight, {1.0f, 2.0f, 3.0f, 4.0f});
    Tensor<float> rowMajorGpu({1, 2, 2});
    Tensor<float> rowMajorCpu({1, 2, 2});
    runFwdParity(token, rowMajorWeight, offsets, rowMajorGpu, rowMajorCpu, Mode::NONE, 0, 1e-5f);

    Tensor<float> colMajorWeight({1, 2, 2}, {4, 1, 2});
    setFloatValues(colMajorWeight, {1.0f, 3.0f, 2.0f, 4.0f});
    Tensor<float> colMajorGpu({1, 2, 2});
    Tensor<float> colMajorCpu({1, 2, 2});
    runFwdParity(token, colMajorWeight, offsets, colMajorGpu, colMajorCpu, Mode::NONE, 0, 1e-5f);
}

TEST(TestGpuMoeGroupedMatmulFwdRef, NonPackedStridesAndStridedRoutingMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    // Non-packed strides for operands and routing tensors.
    Tensor<float> token({1, TOKEN_ROWS, K}, {32, 7, 2});
    Tensor<float> weight({EXPERTS, K, N}, {30, 1, 4});
    Tensor<int32_t> offsets({EXPERTS, 1, 1}, {3, 1, 1});
    Tensor<int32_t> tokenIndex({1, TOKEN_ROWS, 1}, {16, 2, 1});
    Tensor<int32_t> tokenKs({1, TOKEN_ROWS, 1}, {24, 3, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N}, {40, 9, 2});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N}, {40, 9, 2});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    offsets.setHostValue(0, {0, 0, 0});
    offsets.setHostValue(2, {1, 0, 0});
    const std::vector<int32_t> idxVals = {1, 0, 0, 1};
    const std::vector<int32_t> ksVals = {1, 0, 1, 0};
    for(int64_t r = 0; r < TOKEN_ROWS; ++r)
    {
        tokenIndex.setHostValue(idxVals[static_cast<size_t>(r)], {0, r, 0});
        tokenKs.setHostValue(ksVals[static_cast<size_t>(r)], {0, r, 0});
    }

    runFwdParity(token,
                 weight,
                 offsets,
                 outputGpu,
                 outputCpu,
                 Mode::SCATTER,
                 2,
                 matmul::getTolerance<float>(),
                 &tokenIndex,
                 &tokenKs);
}

TEST(TestGpuMoeGroupedMatmulFwdRef, WideComputeMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 6;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, -1.0f, 1.0f, seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});

    runFwdParity<float, float, float, double>(
        token, weight, offsets, outputGpu, outputCpu, Mode::NONE, 0, matmul::getTolerance<float>());
}

// --- Forward Error Cases ---

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnNonMonotonicOffsets)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 1});
    Tensor<float> weight({2, 1, 1});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {2, 1});
    Tensor<float> output({1, 2, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::NONE, 0);
        },
        "FirstTokenOffset must be non-decreasing");
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnOffsetOutOfRange)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 1});
    Tensor<float> weight({2, 1, 1});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {0, 3});
    Tensor<float> output({1, 2, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::NONE, 0);
        },
        "FirstTokenOffset[1] = 3 is out of range");
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnOutOfRangeTokenIndex)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 1});
    Tensor<float> weight({1, 1, 1});
    Tensor<int32_t> offsets({1, 1, 1});
    setInt32Values(offsets, {0});
    Tensor<int32_t> tokenIndex({1, 2, 1});
    setInt32Values(tokenIndex, {0, 2});
    Tensor<float> output({1, 2, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::GATHER, 0, &tokenIndex);
        },
        "routed source row");
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnOutOfRangeTokenKs)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 1});
    Tensor<float> weight({2, 1, 1});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {0, 1});
    Tensor<int32_t> tokenIndex({1, 2, 1});
    setInt32Values(tokenIndex, {0, 0});
    Tensor<int32_t> tokenKs({1, 2, 1});
    setInt32Values(tokenKs, {0, 1});
    Tensor<float> output({1, 2, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::SCATTER, 1, &tokenIndex, &tokenKs);
        },
        "TokenKs[1] = 1 is out of range");
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnDuplicateScatterDestination)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 1});
    Tensor<float> weight({1, 1, 1});
    Tensor<int32_t> offsets({1, 1, 1});
    setInt32Values(offsets, {0});
    Tensor<int32_t> tokenIndex({1, 2, 1});
    setInt32Values(tokenIndex, {0, 0});
    Tensor<int32_t> tokenKs({1, 2, 1});
    setInt32Values(tokenKs, {0, 0});
    Tensor<float> output({1, 2, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::SCATTER, 1, &tokenIndex, &tokenKs);
        },
        "duplicate SCATTER destination row");
}

TEST(TestGpuMoeGroupedMatmulFwdRef, ThrowsOnInvalidShapes)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> token({1, 2, 3});
    Tensor<float> weight({2, 4, 5}); // K mismatch (3 != 4)
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {0, 1});
    Tensor<float> output({1, 2, 5});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, weight, offsets, output, Mode::NONE, 0);
        },
        "token hidden size");

    Tensor<float> validWeight({2, 3, 5});
    Tensor<int32_t> badOffsets({3, 1, 1}); // Not multiple of expertCount (2)
    setInt32Values(badOffsets, {0, 1, 2});
    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
                token, validWeight, badOffsets, output, Mode::NONE, 0);
        },
        "multiple of the expert count");
}

// --- Forward FP16 / BF16 / FP8 ---

TEST(TestGpuMoeGroupedMatmulFwdRefFp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 5;
    constexpr int64_t N = 6;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<HalfType> token({1, TOKEN_ROWS, K});
    Tensor<HalfType> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<int32_t> tokenIndex({1, TOKEN_ROWS, 1});
    Tensor<int32_t> tokenKs({1, TOKEN_ROWS, 1});
    Tensor<HalfType> outputGpu({1, TOKEN_ROWS, N});
    Tensor<HalfType> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        weight, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 2});
    setInt32Values(tokenIndex, {1, 0, 0, 1});
    setInt32Values(tokenKs, {1, 0, 1, 0});

    runFwdParity<HalfType, HalfType, HalfType, float>(token,
                                                      weight,
                                                      offsets,
                                                      outputGpu,
                                                      outputCpu,
                                                      Mode::SCATTER,
                                                      2,
                                                      matmul::getTolerance<HalfType>(),
                                                      &tokenIndex,
                                                      &tokenKs);
}

TEST(TestGpuMoeGroupedMatmulFwdRefFp16, MixedPrecisionMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<HalfType> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<HalfType> outputGpu({1, TOKEN_ROWS, N});
    Tensor<HalfType> outputCpu({1, TOKEN_ROWS, N});

    fillWithRandomValues(token, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(weight, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});

    runFwdParity<HalfType, float, HalfType, float>(token,
                                                   weight,
                                                   offsets,
                                                   outputGpu,
                                                   outputCpu,
                                                   Mode::NONE,
                                                   0,
                                                   matmul::getTolerance<HalfType>());
}

TEST(TestGpuMoeGroupedMatmulFwdRefBfp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 5;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 4;
    constexpr int64_t ROUTED_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<bfloat16> token({1, TOKEN_ROWS, K});
    Tensor<bfloat16> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<int32_t> tokenIndex({1, ROUTED_ROWS, 1});
    Tensor<bfloat16> outputGpu({1, ROUTED_ROWS, N});
    Tensor<bfloat16> outputCpu({1, ROUTED_ROWS, N});

    fillWithRandomValues(token, static_cast<bfloat16>(-1.0f), static_cast<bfloat16>(1.0f), seed);
    fillWithRandomValues(
        weight, static_cast<bfloat16>(-1.0f), static_cast<bfloat16>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 3});
    setInt32Values(tokenIndex, {3, 2, 1, 0, 2, 1});

    runFwdParity<bfloat16, bfloat16, bfloat16, float>(token,
                                                      weight,
                                                      offsets,
                                                      outputGpu,
                                                      outputCpu,
                                                      Mode::GATHER,
                                                      0,
                                                      matmul::getTolerance<bfloat16>(),
                                                      &tokenIndex);
}

TEST(TestGpuMoeGroupedMatmulFwdRefFp8, E4m3AndE5m2MatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<fp8_e4m3> token({1, TOKEN_ROWS, K});
    Tensor<fp8_e5m2> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> outputGpu({1, TOKEN_ROWS, N});
    Tensor<float> outputCpu({1, TOKEN_ROWS, N});

    token.fillWithRandomValues(static_cast<fp8_e4m3>(-1.0f), static_cast<fp8_e4m3>(1.0f), seed);
    weight.fillWithRandomValues(
        static_cast<fp8_e5m2>(-1.0f), static_cast<fp8_e5m2>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 2});

    runFwdParity<fp8_e4m3, fp8_e5m2, float, float>(
        token, weight, offsets, outputGpu, outputCpu, Mode::NONE, 0, 1e-4f);
}

TEST(TestGpuMoeGroupedMatmulFwdRefFp8, FnuzMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<fp8_e4m3_fnuz> token({1, TOKEN_ROWS, K});
    Tensor<fp8_e5m2_fnuz> weight({EXPERTS, K, N});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<fp8_e4m3_fnuz> outputGpu({1, TOKEN_ROWS, N});
    Tensor<fp8_e4m3_fnuz> outputCpu({1, TOKEN_ROWS, N});

    token.fillWithRandomValues(
        static_cast<fp8_e4m3_fnuz>(-1.0f), static_cast<fp8_e4m3_fnuz>(1.0f), seed);
    weight.fillWithRandomValues(
        static_cast<fp8_e5m2_fnuz>(-1.0f), static_cast<fp8_e5m2_fnuz>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 2});

    runFwdParity<fp8_e4m3_fnuz, fp8_e5m2_fnuz, fp8_e4m3_fnuz, float>(token,
                                                                     weight,
                                                                     offsets,
                                                                     outputGpu,
                                                                     outputCpu,
                                                                     Mode::NONE,
                                                                     0,
                                                                     1e-2f,
                                                                     nullptr,
                                                                     nullptr,
                                                                     3e-1f);
}

// --- Backward FP32 (MatchesCpuRef registered in quick tier) ---

TEST(TestGpuMoeGroupedMatmulBwdRef, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 3;
    constexpr int64_t K = 7;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 10;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> doutput({1, TOKEN_ROWS, N});
    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> dweightGpu({EXPERTS, K, N}, moeGroupedMatmulBwdDweightStrides({EXPERTS, K, N}));
    Tensor<float> dweightCpu({EXPERTS, K, N}, moeGroupedMatmulBwdDweightStrides({EXPERTS, K, N}));

    fillWithRandomValues(doutput, -1.0f, 1.0f, seed);
    fillWithRandomValues(token, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 3, 7});

    runBwdParity(doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<float>());
}

TEST(TestGpuMoeGroupedMatmulBwdRef, EmptyExpertRangesAreZeroFilled)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 3;
    constexpr int64_t K = 3;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 5;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> doutput({1, TOKEN_ROWS, N});
    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> dweightGpu({EXPERTS, K, N});
    Tensor<float> dweightCpu({EXPERTS, K, N});

    fillWithRandomValues(doutput, -1.0f, 1.0f, seed);
    fillWithRandomValues(token, -1.0f, 1.0f, seed + 1);
    // Expert 0 has [0, 0) empty; expert 2 has [5, 5) empty.
    setInt32Values(offsets, {0, 0, 5});
    dweightGpu.fillWithValue(999.0f);
    dweightCpu.fillWithValue(999.0f);

    runBwdParity(doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<float>());

    dweightGpu.memory().hostData();
    for(const int64_t e : {0, 2})
    {
        for(int64_t k = 0; k < K; ++k)
        {
            for(int64_t n = 0; n < N; ++n)
            {
                EXPECT_FLOAT_EQ(dweightGpu.getHostValue({e, k, n}), 0.0f);
            }
        }
    }
}

TEST(TestGpuMoeGroupedMatmulBwdRef, RowMajorAndColumnMajorDweightMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> doutput({1, TOKEN_ROWS, N});
    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});

    fillWithRandomValues(doutput, -1.0f, 1.0f, seed);
    fillWithRandomValues(token, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});

    Tensor<float> rowMajorGpu({EXPERTS, K, N}, {K * N, N, 1});
    Tensor<float> rowMajorCpu({EXPERTS, K, N}, {K * N, N, 1});
    runBwdParity(doutput, token, offsets, rowMajorGpu, rowMajorCpu, matmul::getTolerance<float>());

    Tensor<float> colMajorGpu({EXPERTS, K, N}, {K * N, 1, K});
    Tensor<float> colMajorCpu({EXPERTS, K, N}, {K * N, 1, K});
    runBwdParity(doutput, token, offsets, colMajorGpu, colMajorCpu, matmul::getTolerance<float>());
}

TEST(TestGpuMoeGroupedMatmulBwdRef, NonPackedStridesAndStridedOffsetsMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 4;
    constexpr int64_t TOKEN_ROWS = 5;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> doutput({1, TOKEN_ROWS, N}, {50, 9, 2});
    Tensor<float> token({1, TOKEN_ROWS, K}, {40, 7, 2});
    Tensor<int32_t> offsets({EXPERTS, 1, 1}, {3, 1, 1});
    Tensor<float> dweightGpu({EXPERTS, K, N}, {30, 1, 4});
    Tensor<float> dweightCpu({EXPERTS, K, N}, {30, 1, 4});

    fillWithRandomValues(doutput, -1.0f, 1.0f, seed);
    fillWithRandomValues(token, -1.0f, 1.0f, seed + 1);
    offsets.setHostValue(0, {0, 0, 0});
    offsets.setHostValue(3, {1, 0, 0});

    runBwdParity(doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<float>());
}

TEST(TestGpuMoeGroupedMatmulBwdRef, WideComputeMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 5;
    constexpr int64_t N = 6;
    constexpr int64_t TOKEN_ROWS = 8;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<float> doutput({1, TOKEN_ROWS, N});
    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> dweightGpu({EXPERTS, K, N});
    Tensor<float> dweightCpu({EXPERTS, K, N});

    fillWithRandomValues(doutput, -1.0f, 1.0f, seed);
    fillWithRandomValues(token, -1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 5});

    runBwdParity<float, float, float, double>(
        doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<float>());
}

// --- Backward Error Cases ---

TEST(TestGpuMoeGroupedMatmulBwdRef, ThrowsOnNonZeroFirstOffset)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> doutput({1, 2, 1});
    Tensor<float> token({1, 2, 1});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {1, 2});
    Tensor<float> dweight({2, 1, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::backward<float, float, float, float>(
                doutput, token, offsets, dweight);
        },
        "FirstTokenOffset[0] must be 0");
}

TEST(TestGpuMoeGroupedMatmulBwdRef, ThrowsOnNonMonotonicOffsets)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> doutput({1, 3, 1});
    Tensor<float> token({1, 3, 1});
    Tensor<int32_t> offsets({3, 1, 1});
    setInt32Values(offsets, {0, 2, 1});
    Tensor<float> dweight({3, 1, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::backward<float, float, float, float>(
                doutput, token, offsets, dweight);
        },
        "FirstTokenOffset must be non-decreasing");
}

TEST(TestGpuMoeGroupedMatmulBwdRef, ThrowsOnOffsetExceedingTokenRows)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> doutput({1, 2, 1});
    Tensor<float> token({1, 2, 1});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {0, 3});
    Tensor<float> dweight({2, 1, 1});

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::backward<float, float, float, float>(
                doutput, token, offsets, dweight);
        },
        "FirstTokenOffset[1] = 3 is out of range");
}

TEST(TestGpuMoeGroupedMatmulBwdRef, ThrowsOnInvalidShapes)
{
    SKIP_IF_NO_DEVICES();

    Tensor<float> doutput({1, 2, 5});
    Tensor<float> token({1, 2, 3});
    Tensor<int32_t> offsets({2, 1, 1});
    setInt32Values(offsets, {0, 1});
    Tensor<float> badDweight({2, 4, 5}); // K mismatch (3 != 4)

    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::backward<float, float, float, float>(
                doutput, token, offsets, badDweight);
        },
        "token hidden size");

    Tensor<int32_t> badOffsets({3, 1, 1}); // Must equal expertCount (2)
    setInt32Values(badOffsets, {0, 1, 2});
    Tensor<float> validDweight({2, 3, 5});
    expectRejectedWith(
        [&]() {
            GpuFpReferenceMoeGroupedMatmul::backward<float, float, float, float>(
                doutput, token, badOffsets, validDweight);
        },
        "first_token_offset row count must equal the expert count");
}

// --- Backward FP16 / BF16 / FP8 ---

TEST(TestGpuMoeGroupedMatmulBwdRefFp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<HalfType> doutput({1, TOKEN_ROWS, N});
    Tensor<HalfType> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<HalfType> dweightGpu({EXPERTS, K, N});
    Tensor<HalfType> dweightCpu({EXPERTS, K, N});

    fillWithRandomValues(doutput, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed);
    fillWithRandomValues(
        token, static_cast<HalfType>(-1.0f), static_cast<HalfType>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 2});

    runBwdParity<HalfType, HalfType, HalfType, float>(
        doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<HalfType>());
}

TEST(TestGpuMoeGroupedMatmulBwdRefBfp16, MatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<bfloat16> doutput({1, TOKEN_ROWS, N});
    Tensor<bfloat16> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<bfloat16> dweightGpu({EXPERTS, K, N});
    Tensor<bfloat16> dweightCpu({EXPERTS, K, N});

    fillWithRandomValues(doutput, static_cast<bfloat16>(-1.0f), static_cast<bfloat16>(1.0f), seed);
    fillWithRandomValues(
        token, static_cast<bfloat16>(-1.0f), static_cast<bfloat16>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 4});

    runBwdParity<bfloat16, bfloat16, bfloat16, float>(
        doutput, token, offsets, dweightGpu, dweightCpu, matmul::getTolerance<bfloat16>());
}

TEST(TestGpuMoeGroupedMatmulBwdRefFp8, E4m3AndE5m2MatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<fp8_e4m3> doutput({1, TOKEN_ROWS, N});
    Tensor<fp8_e5m2> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<float> dweightGpu({EXPERTS, K, N});
    Tensor<float> dweightCpu({EXPERTS, K, N});

    doutput.fillWithRandomValues(static_cast<fp8_e4m3>(-1.0f), static_cast<fp8_e4m3>(1.0f), seed);
    token.fillWithRandomValues(static_cast<fp8_e5m2>(-1.0f), static_cast<fp8_e5m2>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 3});

    runBwdParity<fp8_e4m3, fp8_e5m2, float, float>(
        doutput, token, offsets, dweightGpu, dweightCpu, 1e-4f);
}

TEST(TestGpuMoeGroupedMatmulBwdRefFp8, FnuzMatchesCpuRef)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t EXPERTS = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    Tensor<fp8_e4m3_fnuz> doutput({1, TOKEN_ROWS, N});
    Tensor<fp8_e5m2_fnuz> token({1, TOKEN_ROWS, K});
    Tensor<int32_t> offsets({EXPERTS, 1, 1});
    Tensor<fp8_e4m3_fnuz> dweightGpu({EXPERTS, K, N});
    Tensor<fp8_e4m3_fnuz> dweightCpu({EXPERTS, K, N});

    doutput.fillWithRandomValues(
        static_cast<fp8_e4m3_fnuz>(-1.0f), static_cast<fp8_e4m3_fnuz>(1.0f), seed);
    token.fillWithRandomValues(
        static_cast<fp8_e5m2_fnuz>(-1.0f), static_cast<fp8_e5m2_fnuz>(1.0f), seed + 1);
    setInt32Values(offsets, {0, 3});

    runBwdParity<fp8_e4m3_fnuz, fp8_e5m2_fnuz, fp8_e4m3_fnuz, float>(
        doutput, token, offsets, dweightGpu, dweightCpu, 1e-2f, 3e-1f);
}
