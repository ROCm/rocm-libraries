// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;
using hipdnn_test_sdk::utilities::reference_rules::acceptsConvolutionFwd;

namespace
{

// Every storage and compute type a graph can name that a reference could plausibly be asked
// about: the float types, the integer types, an fp8 type, BOOLEAN and UNSET.
const std::vector<DataType>& probedTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT8,
                                                  DataType::UINT8,
                                                  DataType::INT32,
                                                  DataType::FP8_E4M3,
                                                  DataType::BOOLEAN};
    return s_types;
}

flatbuffers::FlatBufferBuilder
    convFwdGraph(DataType xType, DataType wType, DataType yType, DataType accumulatorType)
{
    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> wDims = {2, 2, 3, 3};
    const std::vector<int64_t> yDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {32, 16, 4, 1};
    const std::vector<int64_t> wStrides = {18, 9, 3, 1};
    const std::vector<int64_t> yStrides = {32, 16, 4, 1};
    const std::vector<int64_t> padding = {1, 1};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, 1, "x", xType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 2, "w", wType, &wStrides, &wDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 3, "y", yType, &yStrides, &yDims));
    const auto attributes = CreateConvolutionFwdAttributesDirect(
        builder, 1, 2, 3, &padding, &padding, &ones, &ones, ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_fwd",
                                     accumulatorType,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "conv_fwd_parity", accumulatorType, yType, xType, &tensors, &nodes));
    return builder;
}

} // namespace

// Both executors accept a convolution forward graph exactly when the shared rule accepts its
// data types, so neither can drift from the other or from the rule. The rule reads the node's own
// compute type, so the executors keep it: they run with the GRAPH policy.
TEST(TestReferenceDataTypeParity, ConvolutionFwdBothExecutorsFollowRule)
{
    CpuReferenceGraphExecutorAdapter cpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
    GpuReferenceGraphExecutor gpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);

    int accepted = 0;
    for(const auto x : probedTypes())
    {
        for(const auto w : probedTypes())
        {
            for(const auto y : probedTypes())
            {
                for(const auto compute : probedTypes())
                {
                    const auto graph = convFwdGraph(x, w, y, compute);
                    const bool expected = acceptsConvolutionFwd({x, w, y, compute});
                    accepted += expected ? 1 : 0;
                    EXPECT_EQ(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()),
                              expected)
                        << "CPU: x=" << x << " w=" << w << " y=" << y << " compute=" << compute;
                    EXPECT_EQ(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()),
                              expected)
                        << "GPU: x=" << x << " w=" << w << " y=" << y << " compute=" << compute;
                }
            }
        }
    }
    // The probe reaches the accepted set, not only declines.
    EXPECT_GT(accepted, 0);
}
