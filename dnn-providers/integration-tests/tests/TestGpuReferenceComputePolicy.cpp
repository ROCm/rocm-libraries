// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The reference executors compute in at least float by default: a node whose compute type is
// HALF or BFLOAT16 runs in FLOAT, and ReferenceComputePolicy::GRAPH keeps the node's own. A
// convolution that sums 2048 + 1 + 1 (256 + 1 + 1 for bfloat16) tells the two apart: float gives
// the exact sum, 16-bit accumulation rounds each 1 away.
//
//   TestGpuReferenceComputePolicy         no device: the policy reaches both executors
//   TestGpuReferenceComputePolicyDevice   device: the GPU executor computes as the policy says

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/ReferenceGraphExecutorFactory.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Workspace;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::ReferenceExecutorType;
using hipdnn_integration_tests::ReferenceGraphExecutorFactory;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;
using hipdnn_test_sdk::utilities::ReferenceComputePolicy;

namespace
{

constexpr int64_t X_UID = 1;
constexpr int64_t W_UID = 2;
constexpr int64_t Y_UID = 3;
constexpr int64_t CHANNELS = 3;

// y[0] = sum over three channels of x * w, a 1x1 convolution with `ioType` tensors and the node
// compute type `computeType`.
flatbuffers::FlatBufferBuilder convFwdGraph(DataType ioType, DataType computeType)
{
    const std::vector<int64_t> xDims = {1, CHANNELS, 1, 1};
    const std::vector<int64_t> xStrides = {CHANNELS, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 1, 1};
    const std::vector<int64_t> yStrides = {1, 1, 1, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, X_UID, "x", ioType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, W_UID, "w", ioType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, Y_UID, "y", ioType, &yStrides, &yDims));
    const auto attributes = CreateConvolutionFwdAttributesDirect(builder,
                                                                 X_UID,
                                                                 W_UID,
                                                                 Y_UID,
                                                                 &padding,
                                                                 &padding,
                                                                 &ones,
                                                                 &ones,
                                                                 ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_fwd",
                                     computeType,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "compute_policy", computeType, ioType, ioType, &tensors, &nodes));
    return builder;
}

// Runs the convolution on `executor` from x = {large, 1, 1} and w = {1, 1, 1}; returns y.
template <typename T>
float runConvFwdOnDevice(GpuReferenceGraphExecutor& executor,
                         DataType ioType,
                         DataType computeType,
                         float large)
{
    const auto graph = convFwdGraph(ioType, computeType);
    const std::vector<T> x = {T(large), T(1.0f), T(1.0f)};
    const std::vector<T> w(x.size(), T(1.0f));
    T y = T(0.0f);

    const Workspace dX(x.size() * sizeof(T));
    const Workspace dW(w.size() * sizeof(T));
    const Workspace dY(sizeof(T));
    EXPECT_EQ(hipMemcpy(dX.get(), x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);
    EXPECT_EQ(hipMemcpy(dW.get(), w.data(), w.size() * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);
    EXPECT_EQ(hipMemset(dY.get(), 0, sizeof(T)), hipSuccess);

    executor.execute(graph.GetBufferPointer(),
                     graph.GetSize(),
                     {{X_UID, dX.get()}, {W_UID, dW.get()}, {Y_UID, dY.get()}});

    EXPECT_EQ(hipMemcpy(&y, dY.get(), sizeof(T), hipMemcpyDeviceToHost), hipSuccess);
    return static_cast<float>(y);
}

} // namespace

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

TEST(TestGpuReferenceComputePolicy, ExecutorsDefaultToRaisingNarrowCompute)
{
    EXPECT_EQ(GpuReferenceGraphExecutor().policy(), ReferenceComputePolicy::AT_LEAST_FLOAT);
    EXPECT_EQ(CpuReferenceGraphExecutorAdapter().policy(), ReferenceComputePolicy::AT_LEAST_FLOAT);
}

TEST(TestGpuReferenceComputePolicy, FactoryPassesThePolicyToBothExecutors)
{
    for(const auto policy : {ReferenceComputePolicy::AT_LEAST_FLOAT, ReferenceComputePolicy::GRAPH})
    {
        const auto cpu = ReferenceGraphExecutorFactory::create(ReferenceExecutorType::CPU, policy);
        const auto* cpuAdapter = dynamic_cast<const CpuReferenceGraphExecutorAdapter*>(cpu.get());
        ASSERT_NE(cpuAdapter, nullptr);
        EXPECT_EQ(cpuAdapter->policy(), policy);

        const auto gpu = ReferenceGraphExecutorFactory::create(ReferenceExecutorType::GPU, policy);
        const auto* gpuExecutor = dynamic_cast<const GpuReferenceGraphExecutor*>(gpu.get());
        ASSERT_NE(gpuExecutor, nullptr);
        EXPECT_EQ(gpuExecutor->policy(), policy);
    }

    const auto defaulted = ReferenceGraphExecutorFactory::create(ReferenceExecutorType::GPU);
    EXPECT_EQ(dynamic_cast<const GpuReferenceGraphExecutor&>(*defaulted).policy(),
              ReferenceComputePolicy::AT_LEAST_FLOAT);
}

// The default executor computes a node with 16-bit compute in the wide type: the result is the
// exact sum, the one a node with wide compute gets.
TEST(TestGpuReferenceComputePolicyDevice, DefaultPolicyRaisesNarrowCompute)
{
    SKIP_IF_NO_DEVICES();

    GpuReferenceGraphExecutor executor;

    const float wideIeee = runConvFwdOnDevice<hipdnn_data_sdk::types::half>(
        executor, DataType::HALF, DataType::FLOAT, 2048.0f);
    EXPECT_EQ(wideIeee, 2050.0f);
    EXPECT_EQ(runConvFwdOnDevice<hipdnn_data_sdk::types::half>(
                  executor, DataType::HALF, DataType::HALF, 2048.0f),
              wideIeee);

    const float wideBrain = runConvFwdOnDevice<hipdnn_data_sdk::types::bfloat16>(
        executor, DataType::BFLOAT16, DataType::FLOAT, 256.0f);
    EXPECT_EQ(wideBrain, 258.0f);
    EXPECT_EQ(runConvFwdOnDevice<hipdnn_data_sdk::types::bfloat16>(
                  executor, DataType::BFLOAT16, DataType::BFLOAT16, 256.0f),
              wideBrain);
}

// Under GRAPH the node's 16-bit compute type is kept, so the accumulation rounds each 1 away.
// A node with FLOAT compute is not touched by either policy.
TEST(TestGpuReferenceComputePolicyDevice, GraphPolicyKeepsNarrowCompute)
{
    SKIP_IF_NO_DEVICES();

    GpuReferenceGraphExecutor executor(ReferenceComputePolicy::GRAPH);

    const float narrowIeee = runConvFwdOnDevice<hipdnn_data_sdk::types::half>(
        executor, DataType::HALF, DataType::HALF, 2048.0f);
    EXPECT_EQ(narrowIeee, 2048.0f);
    EXPECT_EQ(runConvFwdOnDevice<hipdnn_data_sdk::types::half>(
                  executor, DataType::HALF, DataType::FLOAT, 2048.0f),
              2050.0f);

    const float narrowBrain = runConvFwdOnDevice<hipdnn_data_sdk::types::bfloat16>(
        executor, DataType::BFLOAT16, DataType::BFLOAT16, 256.0f);
    EXPECT_EQ(narrowBrain, 256.0f);
    EXPECT_EQ(runConvFwdOnDevice<hipdnn_data_sdk::types::bfloat16>(
                  executor, DataType::BFLOAT16, DataType::FLOAT, 256.0f),
              258.0f);
}

// NOLINTEND(readability-identifier-naming)
