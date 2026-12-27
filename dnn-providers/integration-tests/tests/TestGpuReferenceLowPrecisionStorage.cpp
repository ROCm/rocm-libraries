// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// The CPU and GPU references store fp8 through different encoders (hipdnn_data_sdk's types and
// gpu_ref::GpuRefFp8). A 1x1 convolution with a unit filter is an identity, so running it on both
// executors checks that decoding and encoding agree bit for bit. Two checks run per fp8 type,
// every code round-tripped and the rounding boundaries; each is one HipRTC compile. The Standard
// instantiation keeps four cases, one per fp8 type, and Comprehensive the other four.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Workspace;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;

namespace
{

struct IdentityOutputs
{
    std::vector<uint8_t> cpu;
    std::vector<uint8_t> gpu;
};

size_t bytesOf(DataType type)
{
    return type == DataType::FLOAT ? sizeof(float) : 1;
}

// y = conv(x, w) with x {1, 1, 1, n}, a 1x1 filter w and FLOAT compute, on both executors.
IdentityOutputs runIdentityConv(DataType ioType,
                                DataType yType,
                                const std::vector<uint8_t>& xBytes,
                                const std::vector<uint8_t>& wBytes)
{
    const auto n = static_cast<int64_t>(xBytes.size() / bytesOf(ioType));
    const std::vector<int64_t> xDims = {1, 1, 1, n};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> xStrides = {n, n, n, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> zeros = {0, 0};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, 1, "x", ioType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 2, "w", ioType, &wStrides, &wDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 3, "y", yType, &xStrides, &xDims));
    const auto attributes = CreateConvolutionFwdAttributesDirect(
        builder, 1, 2, 3, &zeros, &zeros, &ones, &ones, ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "identity_conv",
                                     DataType::FLOAT,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     attributes.Union()));
    builder.Finish(
        CreateGraphDirect(builder, "identity", ioType, yType, DataType::FLOAT, &tensors, &nodes));
    auto* buffer = builder.GetBufferPointer();
    const size_t size = builder.GetSize();

    IdentityOutputs outputs;
    const size_t yByteCount = static_cast<size_t>(n) * bytesOf(yType);

    CpuReferenceGraphExecutorAdapter cpuExecutor;
    EXPECT_TRUE(cpuExecutor.isApplicable(buffer, size));
    std::vector<uint8_t> x = xBytes;
    std::vector<uint8_t> w = wBytes;
    outputs.cpu.assign(yByteCount, 0);
    cpuExecutor.execute(buffer, size, {{1, x.data()}, {2, w.data()}, {3, outputs.cpu.data()}});

    GpuReferenceGraphExecutor gpuExecutor;
    EXPECT_TRUE(gpuExecutor.isApplicable(buffer, size));
    const Workspace<> xDev(xBytes.size());
    const Workspace<> wDev(wBytes.size());
    const Workspace<> yDev(yByteCount);
    EXPECT_EQ(hipMemcpy(xDev.get(), xBytes.data(), xBytes.size(), hipMemcpyHostToDevice),
              hipSuccess);
    EXPECT_EQ(hipMemcpy(wDev.get(), wBytes.data(), wBytes.size(), hipMemcpyHostToDevice),
              hipSuccess);
    gpuExecutor.execute(buffer, size, {{1, xDev.get()}, {2, wDev.get()}, {3, yDev.get()}});
    outputs.gpu.assign(yByteCount, 0);
    EXPECT_EQ(hipMemcpy(outputs.gpu.data(), yDev.get(), yByteCount, hipMemcpyDeviceToHost),
              hipSuccess);
    return outputs;
}

template <typename T>
float decode(uint8_t code)
{
    static_assert(sizeof(T) == 1, "fp8 storage is one byte");
    T value;
    std::memcpy(&value, &code, 1);
    return static_cast<float>(value);
}

template <typename T>
uint8_t encode(float value)
{
    const T typed(value);
    uint8_t code = 0;
    std::memcpy(&code, &typed, 1);
    return code;
}

template <typename T>
void expectEveryCodeRoundTrips(DataType type)
{
    std::vector<uint8_t> codes(256);
    for(size_t i = 0; i < codes.size(); ++i)
    {
        codes[i] = static_cast<uint8_t>(i);
    }
    const auto outputs = runIdentityConv(type, type, codes, {encode<T>(1.0f)});

    for(size_t i = 0; i < codes.size(); ++i)
    {
        const auto code = static_cast<uint8_t>(i);
        EXPECT_EQ(outputs.cpu[i], outputs.gpu[i])
            << type << " code 0x" << std::hex << static_cast<int>(code);
        const float value = decode<T>(code);
        // The accumulator starts at +0, so -0 comes out as +0; NaN codes collapse to one; the
        // encoders saturate, so an E5M2 infinity comes back as the largest finite value.
        if(std::isfinite(value) && (value != 0.0f || !std::signbit(value)))
        {
            EXPECT_EQ(outputs.cpu[i], code)
                << type << " code 0x" << std::hex << static_cast<int>(code);
        }
    }
}

template <typename T>
void expectBoundariesEncodeAlike(DataType type)
{
    std::vector<float> finite;
    for(int code = 0; code < 256; ++code)
    {
        const float value = decode<T>(static_cast<uint8_t>(code));
        if(std::isfinite(value))
        {
            finite.push_back(value);
        }
    }
    std::sort(finite.begin(), finite.end());
    finite.erase(std::unique(finite.begin(), finite.end()), finite.end());

    // Ties, and the floats just either side of them, between every pair of adjacent values, plus
    // values past the largest finite magnitude, non-finite values and tiny values.
    std::vector<float> values;
    for(size_t i = 0; i + 1 < finite.size(); ++i)
    {
        const float tie = (finite[i] + finite[i + 1]) / 2.0f;
        values.push_back(tie);
        values.push_back(std::nextafter(tie, -std::numeric_limits<float>::infinity()));
        values.push_back(std::nextafter(tie, std::numeric_limits<float>::infinity()));
    }
    const float largest = finite.back();
    for(const float v : {largest * 1.0625f,
                         largest * 2.0f,
                         -largest * 2.0f,
                         std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN(),
                         1.0e-30f,
                         -1.0e-30f})
    {
        values.push_back(v);
    }

    std::vector<uint8_t> xBytes(values.size() * sizeof(float));
    std::memcpy(xBytes.data(), values.data(), xBytes.size());
    const float one = 1.0f;
    std::vector<uint8_t> wBytes(sizeof(float));
    std::memcpy(wBytes.data(), &one, sizeof(float));

    const auto outputs = runIdentityConv(DataType::FLOAT, type, xBytes, wBytes);
    for(size_t i = 0; i < values.size(); ++i)
    {
        EXPECT_EQ(outputs.cpu[i], outputs.gpu[i]) << type << " value " << values[i];
        EXPECT_EQ(outputs.cpu[i], encode<T>(values[i])) << type << " value " << values[i];
    }
}

// One check on one fp8 type: the check is a template instance picked for its type.
struct StorageCase
{
    /// The instance name: letters and digits only.
    const char* name;
    DataType type;
    void (*check)(DataType);
};

std::string storageCaseName(const ::testing::TestParamInfo<StorageCase>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuReferenceLowPrecisionStorageDevice : public ::testing::TestWithParam<StorageCase>
{
};

TEST_P(TestGpuReferenceLowPrecisionStorageDevice, IdentityConvAgrees)
{
    SKIP_IF_NO_DEVICES();
    GetParam().check(GetParam().type);
}

// Standard: every code round-tripped for E5M2 and E4M3 FNUZ, the rounding boundaries for E4M3 and
// E5M2 FNUZ, so each of the four fp8 types and the FLOAT source of the boundary check stays in the
// fast tier. Comprehensive: the other check for each type.
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuReferenceLowPrecisionStorageDevice,
    ::testing::Values(
        StorageCase{"RoundTripsEveryCodeE5m2",
                    DataType::FP8_E5M2,
                    &expectEveryCodeRoundTrips<hipdnn_data_sdk::types::fp8_e5m2>},
        StorageCase{"RoundTripsEveryCodeE4m3Fnuz",
                    DataType::FP8_E4M3_FNUZ,
                    &expectEveryCodeRoundTrips<hipdnn_data_sdk::types::fp8_e4m3_fnuz>},
        StorageCase{"EncodesRoundingBoundariesAlikeE4m3",
                    DataType::FP8_E4M3,
                    &expectBoundariesEncodeAlike<hipdnn_data_sdk::types::fp8_e4m3>},
        StorageCase{"EncodesRoundingBoundariesAlikeE5m2Fnuz",
                    DataType::FP8_E5M2_FNUZ,
                    &expectBoundariesEncodeAlike<hipdnn_data_sdk::types::fp8_e5m2_fnuz>}),
    storageCaseName);

INSTANTIATE_TEST_SUITE_P(
    Comprehensive,
    TestGpuReferenceLowPrecisionStorageDevice,
    ::testing::Values(
        StorageCase{"RoundTripsEveryCodeE4m3",
                    DataType::FP8_E4M3,
                    &expectEveryCodeRoundTrips<hipdnn_data_sdk::types::fp8_e4m3>},
        StorageCase{"RoundTripsEveryCodeE5m2Fnuz",
                    DataType::FP8_E5M2_FNUZ,
                    &expectEveryCodeRoundTrips<hipdnn_data_sdk::types::fp8_e5m2_fnuz>},
        StorageCase{"EncodesRoundingBoundariesAlikeE5m2",
                    DataType::FP8_E5M2,
                    &expectBoundariesEncodeAlike<hipdnn_data_sdk::types::fp8_e5m2>},
        StorageCase{"EncodesRoundingBoundariesAlikeE4m3Fnuz",
                    DataType::FP8_E4M3_FNUZ,
                    &expectBoundariesEncodeAlike<hipdnn_data_sdk::types::fp8_e4m3_fnuz>}),
    storageCaseName);
