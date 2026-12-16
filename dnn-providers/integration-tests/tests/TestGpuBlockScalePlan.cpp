// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/BlockScaleQuantizeAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleDequantize.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleQuantize.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <cmath>
#include <cstring>
#include <tuple>

#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuBlockScalePlan.hpp"

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;
using hipdnn_test_sdk::utilities::createValidBlockScaleDequantizeGraph;
using hipdnn_test_sdk::utilities::createValidBlockScaleQuantizeGraph;

namespace
{
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::Graph;
using hipdnn_flatbuffers_sdk::data_objects::GraphT;
using hipdnn_flatbuffers_sdk::data_objects::UnPackGraph;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::CpuFpReferenceBlockScaleDequantize;
using hipdnn_test_sdk::utilities::CpuFpReferenceBlockScaleQuantize;
using hipdnn_test_sdk::utilities::nativeTypeToDataType;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;

std::unique_ptr<GraphT> smallBlockScaleGraph(bool quantize)
{
    const auto builder
        = quantize ? createValidBlockScaleQuantizeGraph() : createValidBlockScaleDequantizeGraph();
    auto graph = UnPackGraph(builder.GetBufferPointer());
    for(const auto& tensor : graph->tensors)
    {
        tensor->dims = {2, 3, 5};
        tensor->strides = {15, 5, 1};
    }
    if(quantize)
    {
        auto* attributes = graph->nodes[0]->attributes.AsBlockScaleQuantizeAttributes();
        attributes->block_size = 2;
        graph->tensors[2]->dims = {2, 2, 5};
        graph->tensors[2]->strides = {10, 5, 1};
    }
    else
    {
        auto* attributes = graph->nodes[0]->attributes.AsBlockScaleDequantizeAttributes();
        attributes->block_size = {2, 2};
        graph->tensors[1]->dims = {2, 2, 3};
        graph->tensors[1]->strides = {6, 3, 1};
    }
    return graph;
}

flatbuffers::FlatBufferBuilder packGraph(const GraphT& graph)
{
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, &graph));
    return builder;
}

bool builderIsApplicable(const GraphWrapper& graph, bool quantize)
{
    if(quantize)
    {
        const GpuBlockScaleQuantizePlanBuilder builder;
        return builder.isApplicable(graph.getNode(0), graph.getTensorMap());
    }
    const GpuBlockScaleDequantizePlanBuilder builder;
    return builder.isApplicable(graph.getNode(0), graph.getTensorMap());
}

template <typename T>
void expectMatchingTensors(Tensor<T>& actual, Tensor<T>& expected)
{
    actual.memory().hostData();
    for(int64_t batch = 0; batch < actual.dims()[0]; ++batch)
    {
        for(int64_t row = 0; row < actual.dims()[1]; ++row)
        {
            for(int64_t column = 0; column < actual.dims()[2]; ++column)
            {
                EXPECT_FLOAT_EQ(static_cast<float>(actual.getHostValue(batch, row, column)),
                                static_cast<float>(expected.getHostValue(batch, row, column)));
            }
        }
    }
}

template <typename RealType = float, typename QuantizedType = float, typename ScaleType = float>
void executeQuantizeGraph(std::optional<int64_t> axis)
{
    const auto graph = smallBlockScaleGraph(true);
    auto* attributes = graph->nodes[0]->attributes.AsBlockScaleQuantizeAttributes();
    attributes->axis = axis;
    const auto targetAxis = static_cast<size_t>(axis.value_or(2));
    auto& scaleAttr = *graph->tensors[2];
    scaleAttr.dims = graph->tensors[0]->dims;
    scaleAttr.dims[targetAxis] = (scaleAttr.dims[targetAxis] + 1) / 2;
    scaleAttr.strides = hipdnn_data_sdk::utilities::generateStrides(scaleAttr.dims);
    graph->tensors[0]->data_type = nativeTypeToDataType<RealType>();
    graph->tensors[1]->data_type = nativeTypeToDataType<QuantizedType>();
    graph->tensors[1]->strides = {1, 10, 2};
    scaleAttr.data_type = nativeTypeToDataType<ScaleType>();
    const auto builder = packGraph(*graph);
    GpuReferenceGraphExecutor gpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    Tensor<RealType> x({2, 3, 5});
    Tensor<QuantizedType> gpuY({2, 3, 5}, {1, 10, 2});
    Tensor<QuantizedType> cpuY({2, 3, 5}, {1, 10, 2});
    Tensor<ScaleType> gpuScale(scaleAttr.dims, scaleAttr.strides);
    Tensor<ScaleType> cpuScale(scaleAttr.dims, scaleAttr.strides);
    for(int64_t batch = 0; batch < 2; ++batch)
    {
        for(int64_t row = 0; row < 3; ++row)
        {
            for(int64_t column = 0; column < 5; ++column)
            {
                x.setHostValue(
                    static_cast<RealType>(static_cast<float>(batch * 15 + row * 5 + column - 12)),
                    batch,
                    row,
                    column);
            }
        }
    }
    gpuExecutor.execute(
        builder.GetBufferPointer(),
        builder.GetSize(),
        {{1, x.rawDeviceData()}, {2, gpuY.rawDeviceData()}, {3, gpuScale.rawDeviceData()}});
    gpuY.markDeviceModified();
    gpuScale.markDeviceModified();
    CpuFpReferenceBlockScaleQuantize::quantize(x, cpuY, cpuScale, 2, axis);
    expectMatchingTensors(gpuY, cpuY);
    expectMatchingTensors(gpuScale, cpuScale);
}

template <typename XType = float, typename ScaleType = float, typename YType = float>
void executeDequantizeGraph(bool isNegativeScale)
{
    const auto graph = smallBlockScaleGraph(false);
    graph->nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->is_negative_scale
        = isNegativeScale;
    graph->tensors[0]->data_type = nativeTypeToDataType<XType>();
    graph->tensors[1]->data_type = nativeTypeToDataType<ScaleType>();
    graph->tensors[2]->data_type = nativeTypeToDataType<YType>();
    graph->tensors[2]->strides = {1, 10, 2};
    const auto builder = packGraph(*graph);
    GpuReferenceGraphExecutor gpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    Tensor<XType> x({2, 3, 5});
    Tensor<ScaleType> scale({2, 2, 3});
    Tensor<YType> gpuY({2, 3, 5}, {1, 10, 2});
    Tensor<YType> cpuY({2, 3, 5}, {1, 10, 2});
    for(int64_t batch = 0; batch < 2; ++batch)
    {
        for(int64_t row = 0; row < 3; ++row)
        {
            for(int64_t column = 0; column < 5; ++column)
            {
                x.setHostValue(
                    static_cast<XType>(static_cast<float>(column - row)), batch, row, column);
            }
        }
        for(int64_t row = 0; row < 2; ++row)
        {
            for(int64_t column = 0; column < 3; ++column)
            {
                scale.setHostValue(static_cast<ScaleType>(static_cast<float>(row + column + 1)),
                                   batch,
                                   row,
                                   column);
            }
        }
    }
    gpuExecutor.execute(
        builder.GetBufferPointer(),
        builder.GetSize(),
        {{1, x.rawDeviceData()}, {2, scale.rawDeviceData()}, {3, gpuY.rawDeviceData()}});
    gpuY.markDeviceModified();
    CpuFpReferenceBlockScaleDequantize::dequantize(x, scale, cpuY, {2, 2}, isNegativeScale);
    expectMatchingTensors(gpuY, cpuY);
}

enum class InvalidMetadata
{
    ZERO_BLOCK_SIZE,
    NEGATIVE_BLOCK_SIZE,
    IO_DIMS_MISMATCH,
    SCALE_RANK_MISMATCH,
    SCALE_DIMS_MISMATCH,
    NON_FLOAT_COMPUTE,
    EMPTY_DIMS
};
} // namespace

class TestGpuBlockScaleInvalidMetadata
    : public ::testing::TestWithParam<std::tuple<bool, InvalidMetadata>>
{
};

TEST_P(TestGpuBlockScaleInvalidMetadata, IsNotApplicable)
{
    const auto [quantize, invalid] = GetParam();
    const auto graph = smallBlockScaleGraph(quantize);
    auto builder = packGraph(*graph);
    ASSERT_TRUE(
        builderIsApplicable(GraphWrapper(builder.GetBufferPointer(), builder.GetSize()), quantize));
    const size_t scaleIndex = quantize ? 2 : 1;
    const size_t yIndex = quantize ? 1 : 2;
    switch(invalid)
    {
    case InvalidMetadata::ZERO_BLOCK_SIZE:
    case InvalidMetadata::NEGATIVE_BLOCK_SIZE:
    {
        const auto blockSize = invalid == InvalidMetadata::ZERO_BLOCK_SIZE ? 0 : -1;
        if(quantize)
        {
            graph->nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->block_size = blockSize;
        }
        else
        {
            graph->nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size
                = {blockSize, 2};
        }
        break;
    }
    case InvalidMetadata::IO_DIMS_MISMATCH:
        --graph->tensors[yIndex]->dims.back();
        break;
    case InvalidMetadata::SCALE_RANK_MISMATCH:
        graph->tensors[scaleIndex]->dims.pop_back();
        graph->tensors[scaleIndex]->strides.pop_back();
        break;
    case InvalidMetadata::SCALE_DIMS_MISMATCH:
        // Dequantize allows padded scales (> ceil), so only under-sized (< ceil) is invalid;
        // quantize requires exact scale dims.
        if(quantize)
        {
            ++graph->tensors[scaleIndex]->dims.back();
        }
        else
        {
            --graph->tensors[scaleIndex]->dims.back();
        }
        break;
    case InvalidMetadata::NON_FLOAT_COMPUTE:
        graph->nodes[0]->compute_data_type = DataType::DOUBLE;
        break;
    case InvalidMetadata::EMPTY_DIMS:
        for(const auto& tensor : graph->tensors)
        {
            tensor->dims.clear();
            tensor->strides.clear();
        }
        break;
    default:
        FAIL() << "Unknown invalid-metadata case";
    }
    builder = packGraph(*graph);
    const GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(builderIsApplicable(wrapper, quantize));
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

INSTANTIATE_TEST_SUITE_P(InvalidArguments,
                         TestGpuBlockScaleInvalidMetadata,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Values(InvalidMetadata::ZERO_BLOCK_SIZE,
                                                              InvalidMetadata::NEGATIVE_BLOCK_SIZE,
                                                              InvalidMetadata::IO_DIMS_MISMATCH,
                                                              InvalidMetadata::SCALE_RANK_MISMATCH,
                                                              InvalidMetadata::SCALE_DIMS_MISMATCH,
                                                              InvalidMetadata::NON_FLOAT_COMPUTE,
                                                              InvalidMetadata::EMPTY_DIMS)));

TEST(TestGpuBlockScalePlan, InvalidQuantizeAxisIsNotApplicable)
{
    for(const int64_t axis : {-1, 3})
    {
        const auto graph = smallBlockScaleGraph(true);
        graph->nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->axis = axis;
        const auto builder = packGraph(*graph);
        EXPECT_FALSE(
            builderIsApplicable(GraphWrapper(builder.GetBufferPointer(), builder.GetSize()), true));
    }
}

TEST(TestGpuBlockScalePlan, MissingOrOversizedDequantizeBlockSizeIsNotApplicable)
{
    for(const auto& blockSize : std::vector<std::vector<int32_t>>{{}, {1, 1, 2, 2}})
    {
        const auto graph = smallBlockScaleGraph(false);
        graph->nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = blockSize;
        const auto builder = packGraph(*graph);
        EXPECT_FALSE(builderIsApplicable(
            GraphWrapper(builder.GetBufferPointer(), builder.GetSize()), false));
    }
}

TEST(TestGpuBlockScalePlan, RuntimePassByValueTensorIsNotApplicable)
{
    for(const auto quantize : {true, false})
    {
        for(size_t tensorIndex = 0; tensorIndex < 3; ++tensorIndex)
        {
            SCOPED_TRACE(::testing::Message()
                         << "quantize=" << quantize << " tensorIndex=" << tensorIndex);
            const auto graph = smallBlockScaleGraph(quantize);
            auto builder = packGraph(*graph);
            ASSERT_TRUE(builderIsApplicable(
                GraphWrapper(builder.GetBufferPointer(), builder.GetSize()), quantize));
            graph->tensors[tensorIndex]->is_runtime_pass_by_value = true;
            builder = packGraph(*graph);
            EXPECT_FALSE(builderIsApplicable(
                GraphWrapper(builder.GetBufferPointer(), builder.GetSize()), quantize));
            GpuReferenceGraphExecutor executor;
            EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        }
    }
}

TEST(TestGpuBlockScalePlanDevice, ExecuteQuantizeNonLastAxisMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    executeQuantizeGraph(1);
}

TEST(TestGpuBlockScalePlanDevice, ExecuteQuantizeWithoutAxisMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    executeQuantizeGraph(std::nullopt);
}

TEST(TestGpuBlockScalePlanDevice, ExecuteDequantizeNegativeScaleMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    executeDequantizeGraph(true);
}

TEST(TestGpuBlockScalePlan, QuantizeFloatGraphIsApplicable)
{
    const auto graph = createValidBlockScaleQuantizeGraph();
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, DequantizeFloatGraphIsApplicable)
{
    const auto graph = createValidBlockScaleDequantizeGraph();
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, CompactMxGraphIsApplicable)
{
    const auto graph = createValidBlockScaleDequantizeGraph({65536, 2048, 64, 1},
                                                            {2, 32, 32, 64},
                                                            DataType::FP4_E2M1,
                                                            DataType::FLOAT,
                                                            false,
                                                            DataType::FP8_E8M0,
                                                            DataType::FLOAT);
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, InvalidScaleDimensionsAreNotApplicable)
{
    const auto graph
        = createValidBlockScaleQuantizeGraph({2, 64, 32, 32}, {65536, 1024, 32, 1}, {2, 3, 32, 32});
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, RankSixGraphIsApplicable)
{
    const auto quantizeGraph = createValidBlockScaleQuantizeGraph({1, 2, 3, 4, 5, 6},
                                                                  {720, 360, 120, 30, 6, 1},
                                                                  {1, 1, 3, 4, 5, 6},
                                                                  {360, 360, 120, 30, 6, 1});
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(quantizeGraph.GetBufferPointer(), quantizeGraph.GetSize()));

    const auto dequantizeGraph
        = createValidBlockScaleDequantizeGraph({720, 360, 120, 30, 6, 1}, {1, 2, 3, 4, 5, 6});
    const auto deq6 = hipdnn_test_sdk::utilities::mutateGraph(
        dequantizeGraph, [](hipdnn_flatbuffers_sdk::data_objects::GraphT& g) {
            g.tensors[1]->dims = {1, 2, 3, 4, 5, 1};
            g.tensors[1]->strides = {120, 60, 20, 5, 1, 1};
            g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {6};
        });
    EXPECT_TRUE(executor.isApplicable(deq6.GetBufferPointer(), deq6.GetSize()));
}

TEST(TestGpuBlockScalePlan, PaddedScaleDequantizeGraphIsApplicable)
{
    const auto base = smallBlockScaleGraph(false);
    base->tensors[1]->dims = {2, 4, 5};
    base->tensors[1]->strides = {20, 5, 1};
    const auto builder = packGraph(*base);
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuBlockScalePlan, BakedPassByValueTensorIsNotApplicable)
{
    for(const auto quantize : {true, false})
    {
        for(size_t tensorIndex = 0; tensorIndex < 3; ++tensorIndex)
        {
            const auto graph = smallBlockScaleGraph(quantize);
            graph->tensors[tensorIndex]->value.Set(
                hipdnn_flatbuffers_sdk::data_objects::Float32Value(1.0f));
            const auto builder = packGraph(*graph);
            const GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
            EXPECT_FALSE(builderIsApplicable(wrapper, quantize));
            GpuReferenceGraphExecutor executor;
            EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        }
    }
}

TEST(TestGpuBlockScalePlan, UnsupportedCompactTypeCombinationIsNotApplicable)
{
    const auto graph = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                          {65536, 1024, 32, 1},
                                                          {2, 2, 32, 32},
                                                          {2048, 1024, 32, 1},
                                                          32,
                                                          DataType::FLOAT,
                                                          DataType::FP4_E2M1,
                                                          DataType::FLOAT);
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, NonFloatComputeIsNotApplicable)
{
    const auto graph = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                          {65536, 1024, 32, 1},
                                                          {2, 2, 32, 32},
                                                          {2048, 1024, 32, 1},
                                                          32,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::DOUBLE);
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestGpuBlockScalePlan, RaggedTensorIsNotApplicable)
{
    const auto graph = createValidBlockScaleQuantizeGraph();
    auto ragged
        = hipdnn_integration_tests::test_utils::markFirstTensorRagged(graph.GetBufferPointer());
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(ragged.data(), ragged.size()));
}

TEST(TestGpuBlockScalePlan, VirtualSubByteTensorRequiresPositiveDenseStrides)
{
    const std::vector<int64_t> dims{2, 32};
    const std::vector<int64_t> scaleDims{2, 1};
    const std::vector<int64_t> scaleStrides{1, 1};

    for(const auto quantize : {true, false})
    {
        for(const auto& [strides, expectedApplicable] :
            {std::make_pair(std::vector<int64_t>{32, 1}, true),
             std::make_pair(std::vector<int64_t>{1, 2}, true),
             std::make_pair(std::vector<int64_t>{64, 1}, false),
             std::make_pair(std::vector<int64_t>{0, 1}, false)})
        {
            SCOPED_TRACE(::testing::Message() << "quantize=" << quantize << " strides={"
                                              << strides[0] << ", " << strides[1] << "}");
            flatbuffers::FlatBufferBuilder builder;
            if(quantize)
            {
                builder = createValidBlockScaleQuantizeGraph(dims,
                                                             {32, 1},
                                                             scaleDims,
                                                             scaleStrides,
                                                             32,
                                                             DataType::FLOAT,
                                                             DataType::FP4_E2M1,
                                                             DataType::FP8_E8M0,
                                                             DataType::FLOAT);
                const auto graph = UnPackGraph(builder.GetBufferPointer());
                graph->tensors[1]->virtual_ = true;
                graph->tensors[1]->strides = strides;
                const auto packed = packGraph(*graph);
                const GraphWrapper wrapper(packed.GetBufferPointer(), packed.GetSize());
                EXPECT_EQ(builderIsApplicable(wrapper, true), expectedApplicable);
            }
            else
            {
                builder = createValidBlockScaleDequantizeGraph(strides,
                                                               dims,
                                                               DataType::FP4_E2M1,
                                                               DataType::FLOAT,
                                                               false,
                                                               DataType::FP8_E8M0,
                                                               DataType::FLOAT);
                const auto graph = UnPackGraph(builder.GetBufferPointer());
                graph->tensors[0]->virtual_ = true;
                graph->tensors[1]->dims = scaleDims;
                graph->tensors[1]->strides = scaleStrides;
                graph->nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {32};
                const auto packed = packGraph(*graph);
                const GraphWrapper wrapper(packed.GetBufferPointer(), packed.GetSize());
                EXPECT_EQ(builderIsApplicable(wrapper, false), expectedApplicable);
            }
        }
    }
}

TEST(TestGpuBlockScalePlan, BuildersBuildTheirPlans)
{
    for(const auto quantize : {true, false})
    {
        const auto graph = smallBlockScaleGraph(quantize);
        const auto builder = packGraph(*graph);
        const GraphWrapper wrapper(builder.GetBufferPointer(), builder.GetSize());
        std::unique_ptr<IGpuGraphNodePlanExecutor> plan;
        if(quantize)
        {
            plan = GpuBlockScaleQuantizePlanBuilder().buildNodePlan(wrapper, wrapper.getNode(0));
            EXPECT_NE(dynamic_cast<GpuBlockScaleQuantizePlan*>(plan.get()), nullptr);
        }
        else
        {
            plan = GpuBlockScaleDequantizePlanBuilder().buildNodePlan(wrapper, wrapper.getNode(0));
            EXPECT_NE(dynamic_cast<GpuBlockScaleDequantizePlan*>(plan.get()), nullptr);
        }
    }
}

// The rule, not a list of pairs, decides: a type pair no one registered by hand is accepted when
// the rule accepts it.
TEST(TestGpuBlockScalePlan, FamilyCombinationsBeyondTheOldPairsAreApplicable)
{
    GpuReferenceGraphExecutor executor;
    const auto quantize = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                             {65536, 1024, 32, 1},
                                                             {2, 2, 32, 32},
                                                             {2048, 1024, 32, 1},
                                                             32,
                                                             DataType::BFLOAT16,
                                                             DataType::FP8_E5M2_FNUZ,
                                                             DataType::FLOAT);
    EXPECT_TRUE(executor.isApplicable(quantize.GetBufferPointer(), quantize.GetSize()));

    const auto dequantize = createValidBlockScaleDequantizeGraph({65536, 2048, 64, 1},
                                                                 {2, 32, 32, 64},
                                                                 DataType::FP6_E3M2,
                                                                 DataType::FLOAT,
                                                                 false,
                                                                 DataType::FP8_E8M0,
                                                                 DataType::BFLOAT16);
    EXPECT_TRUE(executor.isApplicable(dequantize.GetBufferPointer(), dequantize.GetSize()));
}

TEST(TestGpuBlockScalePlanDevice, ExecuteRankSixQuantizeAndDequantizeMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> xDims{1, 2, 2, 3, 2, 4};
    const auto xStrides = hipdnn_data_sdk::utilities::generateStrides(xDims);
    const std::vector<int64_t> scaleDims{1, 2, 2, 3, 2, 2};
    const auto scaleStrides = hipdnn_data_sdk::utilities::generateStrides(scaleDims);

    const auto qBuilder = createValidBlockScaleQuantizeGraph(xDims,
                                                             xStrides,
                                                             scaleDims,
                                                             scaleStrides,
                                                             2,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             flatbuffers::Optional<int64_t>(5));
    GpuReferenceGraphExecutor gpuExecutor;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(qBuilder.GetBufferPointer(), qBuilder.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(qBuilder.GetBufferPointer(), qBuilder.GetSize()));

    Tensor<float> x(xDims);
    x.fillWithRandomValues(-3.0f, 3.0f, 11);
    Tensor<float> gpuY(xDims);
    Tensor<float> cpuY(xDims);
    Tensor<float> gpuScale(scaleDims);
    Tensor<float> cpuScale(scaleDims);

    gpuExecutor.execute(
        qBuilder.GetBufferPointer(),
        qBuilder.GetSize(),
        {{1, x.rawDeviceData()}, {2, gpuY.rawDeviceData()}, {3, gpuScale.rawDeviceData()}});
    cpuExecutor.execute(
        qBuilder.GetBufferPointer(),
        qBuilder.GetSize(),
        {{1, x.rawHostData()}, {2, cpuY.rawHostData()}, {3, cpuScale.rawHostData()}});

    gpuY.markDeviceModified();
    gpuScale.markDeviceModified();
    gpuY.memory().hostData();
    gpuScale.memory().hostData();

    const size_t nElem = x.elementCount();
    const auto* gpuYBuf = static_cast<const float*>(gpuY.rawHostData());
    const auto* cpuYBuf = static_cast<const float*>(cpuY.rawHostData());
    for(size_t i = 0; i < nElem; ++i)
    {
        EXPECT_NEAR(gpuYBuf[i], cpuYBuf[i], 1e-5f);
    }

    const auto dBuilder = hipdnn_test_sdk::utilities::mutateGraph(
        createValidBlockScaleDequantizeGraph(xStrides, xDims), [&](GraphT& g) {
            g.tensors[1]->dims = scaleDims;
            g.tensors[1]->strides = scaleStrides;
            g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {2};
        });
    ASSERT_TRUE(gpuExecutor.isApplicable(dBuilder.GetBufferPointer(), dBuilder.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(dBuilder.GetBufferPointer(), dBuilder.GetSize()));

    Tensor<float> gpuDeqY(xDims);
    Tensor<float> cpuDeqY(xDims);
    gpuExecutor.execute(
        dBuilder.GetBufferPointer(),
        dBuilder.GetSize(),
        {{1, gpuY.rawDeviceData()}, {2, gpuScale.rawDeviceData()}, {3, gpuDeqY.rawDeviceData()}});
    cpuExecutor.execute(
        dBuilder.GetBufferPointer(),
        dBuilder.GetSize(),
        {{1, cpuY.rawHostData()}, {2, cpuScale.rawHostData()}, {3, cpuDeqY.rawHostData()}});

    gpuDeqY.markDeviceModified();
    gpuDeqY.memory().hostData();
    const auto* gpuDeqBuf = static_cast<const float*>(gpuDeqY.rawHostData());
    const auto* cpuDeqBuf = static_cast<const float*>(cpuDeqY.rawHostData());
    for(size_t i = 0; i < nElem; ++i)
    {
        EXPECT_NEAR(gpuDeqBuf[i], cpuDeqBuf[i], 1e-5f);
    }
}

TEST(TestGpuBlockScalePlanDevice, ExecuteDequantizePaddedScaleMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const auto graph = smallBlockScaleGraph(false);
    // Required scale dims for {2, 3, 5} with blockSize={2, 2} are {2, 2, 3}.
    // Pad scale to {2, 4, 5} with sentinel values in padded slots.
    graph->tensors[1]->dims = {2, 4, 5};
    graph->tensors[1]->strides = {20, 5, 1};
    const auto builder = packGraph(*graph);

    GpuReferenceGraphExecutor gpuExecutor;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    Tensor<float> x({2, 3, 5});
    x.fillWithRandomValues(-2.0f, 2.0f, 21);
    Tensor<float> scale({2, 4, 5});
    scale.fillWithValue(999.0f);
    for(int64_t b = 0; b < 2; ++b)
    {
        for(int64_t r = 0; r < 2; ++r)
        {
            for(int64_t c = 0; c < 3; ++c)
            {
                scale.setHostValue(static_cast<float>(b * 6 + r * 3 + c + 1) * 0.25f, b, r, c);
            }
        }
    }
    Tensor<float> gpuY({2, 3, 5});
    Tensor<float> cpuY({2, 3, 5});

    gpuExecutor.execute(
        builder.GetBufferPointer(),
        builder.GetSize(),
        {{1, x.rawDeviceData()}, {2, scale.rawDeviceData()}, {3, gpuY.rawDeviceData()}});
    cpuExecutor.execute(builder.GetBufferPointer(),
                        builder.GetSize(),
                        {{1, x.rawHostData()}, {2, scale.rawHostData()}, {3, cpuY.rawHostData()}});

    gpuY.markDeviceModified();
    expectMatchingTensors(gpuY, cpuY);
}

TEST(TestGpuBlockScalePlanDevice, ExecuteQuantizeWithTransposeHintAndFrontendInferenceMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> xDims{2, 4, 6};
    const std::vector<int64_t> xStrides = hipdnn_data_sdk::utilities::generateStrides(xDims);
    const int64_t axis = 1;

    // Exercise frontend infer_properties_node() with transpose=true to verify stride contract.
    hipdnn_frontend::graph::Graph feGraph;
    feGraph.set_io_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT);
    const auto feX = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    feX->set_uid(1).set_name("x").set_dim(xDims).set_stride(xStrides).set_data_type(
        hipdnn_frontend::DataType::FLOAT);
    hipdnn_frontend::graph::BlockScaleQuantizeAttributes feAttrs;
    feAttrs.set_block_size(2).set_axis(axis).set_transpose(true);
    auto [feY, feScale] = feGraph.block_scale_quantize(feX, feAttrs);
    feY->set_output(true);
    feScale->set_output(true);
    const auto err = feGraph.validate();
    ASSERT_TRUE(err.is_good()) << err.err_msg;

    const std::vector<int64_t> scaleDims = feScale->get_dim();
    const auto expectedYStrides
        = hipdnn_data_sdk::utilities::generateStridesWithPackedAxis(xStrides, xDims, xDims, axis);
    const auto expectedScaleStrides = hipdnn_data_sdk::utilities::generateStridesWithPackedAxis(
        xStrides, xDims, scaleDims, axis);
    EXPECT_EQ(feY->get_stride(), expectedYStrides);
    EXPECT_EQ(feScale->get_stride(), expectedScaleStrides);

    const auto builder = hipdnn_test_sdk::utilities::mutateGraph(
        createValidBlockScaleQuantizeGraph(xDims,
                                           xStrides,
                                           scaleDims,
                                           expectedScaleStrides,
                                           2,
                                           DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::FLOAT,
                                           DataType::FLOAT,
                                           axis),
        [&](GraphT& g) {
            g.tensors[1]->strides = expectedYStrides;
            g.tensors[2]->strides = expectedScaleStrides;
            g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->transpose = true;
        });

    GpuReferenceGraphExecutor gpuExecutor;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    Tensor<float> x(xDims, xStrides);
    x.fillWithRandomValues(-3.0f, 3.0f, 31);
    Tensor<float> gpuY(xDims, expectedYStrides);
    Tensor<float> cpuY(xDims, expectedYStrides);
    Tensor<float> gpuScale(scaleDims, expectedScaleStrides);
    Tensor<float> cpuScale(scaleDims, expectedScaleStrides);

    gpuExecutor.execute(
        builder.GetBufferPointer(),
        builder.GetSize(),
        {{1, x.rawDeviceData()}, {2, gpuY.rawDeviceData()}, {3, gpuScale.rawDeviceData()}});
    cpuExecutor.execute(
        builder.GetBufferPointer(),
        builder.GetSize(),
        {{1, x.rawHostData()}, {2, cpuY.rawHostData()}, {3, cpuScale.rawHostData()}});

    gpuY.markDeviceModified();
    gpuScale.markDeviceModified();
    expectMatchingTensors(gpuY, cpuY);
    gpuScale.memory().hostData();
    for(int64_t b = 0; b < scaleDims[0]; ++b)
    {
        for(int64_t r = 0; r < scaleDims[1]; ++r)
        {
            for(int64_t c = 0; c < scaleDims[2]; ++c)
            {
                EXPECT_FLOAT_EQ(gpuScale.getHostValue(b, r, c), cpuScale.getHostValue(b, r, c));
            }
        }
    }
}

TEST(TestGpuBlockScalePlanDevice, ExecutePackedSubByteQuantizeAndDequantizeMatchCpu)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_data_sdk::types::fp4_e2m1;
    using hipdnn_data_sdk::types::fp6_e2m3;
    using hipdnn_data_sdk::types::fp6_e3m2;
    using hipdnn_data_sdk::types::fp8_e8m0;
    using hipdnn_data_sdk::utilities::PackedFp4Tensor;
    using hipdnn_data_sdk::utilities::PackedFp6Tensor;

    const auto runPair = [](auto tag, DataType subByteType) {
        using SubByteT = decltype(tag);
        using PackedT = std::conditional_t<std::is_same_v<SubByteT, fp4_e2m1>,
                                           PackedFp4Tensor,
                                           PackedFp6Tensor<SubByteT>>;

        const std::vector<int64_t> dims{2, 7};
        const std::vector<int64_t> strides{1, 2}; // column-major dense strides
        const std::vector<int64_t> scaleDims{2, 4};
        const std::vector<int64_t> scaleStrides{4, 1};

        const auto qGraph = createValidBlockScaleQuantizeGraph(dims,
                                                               strides,
                                                               scaleDims,
                                                               scaleStrides,
                                                               2,
                                                               DataType::FLOAT,
                                                               subByteType,
                                                               DataType::FP8_E8M0,
                                                               DataType::FLOAT,
                                                               1);
        GpuReferenceGraphExecutor gpuExecutor;
        hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
        ASSERT_TRUE(gpuExecutor.isApplicable(qGraph.GetBufferPointer(), qGraph.GetSize()));
        ASSERT_TRUE(cpuExecutor.isApplicable(qGraph.GetBufferPointer(), qGraph.GetSize()));

        Tensor<float> x(dims, strides);
        x.fillWithRandomValues(-5.0f, 5.0f, 77);
        PackedT gpuPackedQ(dims, strides);
        Tensor<SubByteT> cpuUnpackedQ(dims, strides);
        Tensor<fp8_e8m0> gpuScale(scaleDims, scaleStrides);
        Tensor<fp8_e8m0> cpuScale(scaleDims, scaleStrides);

        gpuExecutor.execute(qGraph.GetBufferPointer(),
                            qGraph.GetSize(),
                            {{1, x.rawDeviceData()},
                             {2, gpuPackedQ.rawDeviceData()},
                             {3, gpuScale.rawDeviceData()}});
        cpuExecutor.execute(
            qGraph.GetBufferPointer(),
            qGraph.GetSize(),
            {{1, x.rawHostData()}, {2, cpuUnpackedQ.rawHostData()}, {3, cpuScale.rawHostData()}});
        gpuPackedQ.markDeviceModified();
        gpuScale.markDeviceModified();

        const auto dGraph = hipdnn_test_sdk::utilities::mutateGraph(
            createValidBlockScaleDequantizeGraph(strides,
                                                 dims,
                                                 subByteType,
                                                 DataType::FLOAT,
                                                 false,
                                                 DataType::FP8_E8M0,
                                                 DataType::FLOAT),
            [&](GraphT& g) {
                g.tensors[1]->dims = scaleDims;
                g.tensors[1]->strides = scaleStrides;
                g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {2};
            });
        ASSERT_TRUE(gpuExecutor.isApplicable(dGraph.GetBufferPointer(), dGraph.GetSize()));
        ASSERT_TRUE(cpuExecutor.isApplicable(dGraph.GetBufferPointer(), dGraph.GetSize()));

        Tensor<float> gpuOut(dims, strides);
        Tensor<float> cpuOut(dims, strides);
        gpuExecutor.execute(dGraph.GetBufferPointer(),
                            dGraph.GetSize(),
                            {{1, gpuPackedQ.rawDeviceData()},
                             {2, gpuScale.rawDeviceData()},
                             {3, gpuOut.rawDeviceData()}});
        cpuExecutor.execute(dGraph.GetBufferPointer(),
                            dGraph.GetSize(),
                            {{1, cpuUnpackedQ.rawHostData()},
                             {2, cpuScale.rawHostData()},
                             {3, cpuOut.rawHostData()}});
        gpuOut.markDeviceModified();
        gpuOut.memory().hostData();

        for(int64_t r = 0; r < dims[0]; ++r)
        {
            for(int64_t c = 0; c < dims[1]; ++c)
            {
                EXPECT_FLOAT_EQ(gpuOut.getHostValue(r, c), cpuOut.getHostValue(r, c));
            }
        }
    };

    runPair(fp4_e2m1{}, DataType::FP4_E2M1);
    runPair(fp6_e2m3{}, DataType::FP6_E2M3);
    runPair(fp6_e3m2{}, DataType::FP6_E3M2);
}

TEST(TestGpuBlockScalePlanDevice, ExecuteFusedDequantizeMatmulPackedMxMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_data_sdk::types::fp4_e2m1;
    using hipdnn_data_sdk::types::fp6_e2m3;
    using hipdnn_data_sdk::types::fp8_e8m0;
    using hipdnn_data_sdk::utilities::PackedFp4Tensor;
    using hipdnn_data_sdk::utilities::PackedFp6Tensor;

    // Matches the re-enabled BlockScaleDequantizeMatmul MX sweep shape & column-major A strides:
    // A: [4, 32] column-major strides [1, 4], FP4_E2M1, scale [4, 2] blockSize [16]
    // B: [32, 8] row-major strides [8, 1], FP6_E2M3, scale [2, 8] blockSize [16, 1]
    // C: [4, 8] row-major strides [8, 1], FLOAT
    const std::vector<int64_t> aDims{4, 32};
    const std::vector<int64_t> aStrides{1, 4};
    const std::vector<int64_t> saDims{4, 2};
    const std::vector<int64_t> saStrides{2, 1};
    const std::vector<int64_t> bDims{32, 8};
    const std::vector<int64_t> bStrides{8, 1};
    const std::vector<int64_t> sbDims{2, 8};
    const std::vector<int64_t> sbStrides{8, 1};
    const std::vector<int64_t> cDims{4, 8};
    const std::vector<int64_t> cStrides{8, 1};

    flatbuffers::FlatBufferBuilder fb;
    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensors;
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 0, "a_deq", DataType::FLOAT, &aStrides, &aDims, true));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 1, "b_deq", DataType::FLOAT, &bStrides, &bDims, true));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 2, "c", DataType::FLOAT, &cStrides, &cDims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 3, "a", DataType::FP4_E2M1, &aStrides, &aDims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 4, "b", DataType::FP6_E2M3, &bStrides, &bDims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 5, "sa", DataType::FP8_E8M0, &saStrides, &saDims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 6, "sb", DataType::FP8_E8M0, &sbStrides, &sbDims, false));

    const auto bsA = fb.CreateVector(std::vector<int32_t>{16});
    const auto bsB = fb.CreateVector(std::vector<int32_t>{16, 1});
    const auto deqA = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributes(
        fb, 3, 5, 0, bsA, false);
    const auto deqB = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributes(
        fb, 4, 6, 1, bsB, false);
    const auto matmul = hipdnn_flatbuffers_sdk::data_objects::CreateMatmulAttributes(fb, 0, 1, 2);

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        fb,
        "deq_a",
        DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        deqA.Union()));
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        fb,
        "deq_b",
        DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        deqB.Union()));
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        fb,
        "matmul",
        DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes,
        matmul.Union()));

    fb.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        fb, "mx_matmul", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));

    GpuReferenceGraphExecutor gpuExecutor;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(fb.GetBufferPointer(), fb.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(fb.GetBufferPointer(), fb.GetSize()));

    PackedFp4Tensor gpuA(aDims, aStrides);
    Tensor<fp4_e2m1> cpuA(aDims, aStrides);
    gpuA.fillTensorWithRandomValues(-3.0f, 3.0f, 101);
    cpuA.fillTensorWithRandomValues(-3.0f, 3.0f, 101);

    PackedFp6Tensor<fp6_e2m3> gpuB(bDims, bStrides);
    Tensor<fp6_e2m3> cpuB(bDims, bStrides);
    gpuB.fillTensorWithRandomValues(-3.0f, 3.0f, 202);
    cpuB.fillTensorWithRandomValues(-3.0f, 3.0f, 202);

    Tensor<fp8_e8m0> gpuSA(saDims, saStrides);
    Tensor<fp8_e8m0> cpuSA(saDims, saStrides);
    gpuSA.fillTensorWithRandomValues(0.25f, 4.0f, 303);
    cpuSA.fillTensorWithRandomValues(0.25f, 4.0f, 303);

    Tensor<fp8_e8m0> gpuSB(sbDims, sbStrides);
    Tensor<fp8_e8m0> cpuSB(sbDims, sbStrides);
    gpuSB.fillTensorWithRandomValues(0.25f, 4.0f, 404);
    cpuSB.fillTensorWithRandomValues(0.25f, 4.0f, 404);

    Tensor<float> gpuC(cDims, cStrides);
    Tensor<float> cpuC(cDims, cStrides);

    gpuExecutor.execute(fb.GetBufferPointer(),
                        fb.GetSize(),
                        {{2, gpuC.rawDeviceData()},
                         {3, gpuA.rawDeviceData()},
                         {4, gpuB.rawDeviceData()},
                         {5, gpuSA.rawDeviceData()},
                         {6, gpuSB.rawDeviceData()}});
    cpuExecutor.execute(fb.GetBufferPointer(),
                        fb.GetSize(),
                        {{2, cpuC.rawHostData()},
                         {3, cpuA.rawHostData()},
                         {4, cpuB.rawHostData()},
                         {5, cpuSA.rawHostData()},
                         {6, cpuSB.rawHostData()}});

    gpuC.markDeviceModified();
    gpuC.memory().hostData();
    for(int64_t r = 0; r < cDims[0]; ++r)
    {
        for(int64_t c = 0; c < cDims[1]; ++c)
        {
            EXPECT_NEAR(gpuC.getHostValue(r, c), cpuC.getHostValue(r, c), 1e-4f);
        }
    }
}

TEST(TestGpuBlockScalePlanDevice, ExecuteQuantizeDequantizeVirtualPackedSubByteRoundTripMatchesCpu)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims{2, 6};
    const std::vector<int64_t> strides{6, 1};
    const std::vector<int64_t> scaleDims{2, 3};
    const std::vector<int64_t> scaleStrides{3, 1};

    flatbuffers::FlatBufferBuilder fb;
    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensors;
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 1, "x", DataType::FLOAT, &strides, &dims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 2, "q_virtual", DataType::FP4_E2M1, &strides, &dims, true));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 3, "scale", DataType::FP8_E8M0, &scaleStrides, &scaleDims, false));
    tensors.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        fb, 4, "y", DataType::FLOAT, &strides, &dims, false));

    const auto qAttrs = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleQuantizeAttributes(
        fb, 1, 2, 3, 2, 1, false);
    const auto bs = fb.CreateVector(std::vector<int32_t>{2});
    const auto dAttrs = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributes(
        fb, 2, 3, 4, bs, false);

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        fb,
        "quantize",
        DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleQuantizeAttributes,
        qAttrs.Union()));
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        fb,
        "dequantize",
        DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        dAttrs.Union()));

    fb.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        fb, "q_dq_virtual", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));

    GpuReferenceGraphExecutor gpuExecutor;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(fb.GetBufferPointer(), fb.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(fb.GetBufferPointer(), fb.GetSize()));

    Tensor<float> x(dims, strides);
    x.fillWithRandomValues(-4.0f, 4.0f, 505);
    Tensor<hipdnn_data_sdk::types::fp8_e8m0> gpuScale(scaleDims, scaleStrides);
    Tensor<hipdnn_data_sdk::types::fp8_e8m0> cpuScale(scaleDims, scaleStrides);
    Tensor<float> gpuY(dims, strides);
    Tensor<float> cpuY(dims, strides);

    gpuExecutor.execute(
        fb.GetBufferPointer(),
        fb.GetSize(),
        {{1, x.rawDeviceData()}, {3, gpuScale.rawDeviceData()}, {4, gpuY.rawDeviceData()}});
    cpuExecutor.execute(
        fb.GetBufferPointer(),
        fb.GetSize(),
        {{1, x.rawHostData()}, {3, cpuScale.rawHostData()}, {4, cpuY.rawHostData()}});

    gpuY.markDeviceModified();
    gpuY.memory().hostData();
    for(int64_t r = 0; r < dims[0]; ++r)
    {
        for(int64_t c = 0; c < dims[1]; ++c)
        {
            EXPECT_FLOAT_EQ(gpuY.getHostValue(r, c), cpuY.getHostValue(r, c));
        }
    }
}
