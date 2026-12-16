// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuResamplePlan.hpp"
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>
#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleFwd.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

// The flag is omitted from the buffer while false, so it cannot be flipped in place.
flatbuffers::DetachedBuffer markTensorRuntimePassByValue(const void* graphBuffer, int64_t uid)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(graphBuffer)->UnPack());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == uid)
        {
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder.Release();
}

flatbuffers::DetachedBuffer markTensorBakedPassByValue(const void* graphBuffer, int64_t uid)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(graphBuffer)->UnPack());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == uid)
        {
            tensor->is_runtime_pass_by_value = false;
            tensor->value.Set(Float32Value(1.0f));
        }
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder.Release();
}

// `source` with the first two tensors (uids 1 and 2: x and y, or dy and dx) of the given storage
// types and the node of the given compute type.
flatbuffers::FlatBufferBuilder withTypes(const flatbuffers::FlatBufferBuilder& source,
                                         DataType firstType,
                                         DataType secondType,
                                         DataType computeType)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(source.GetBufferPointer())->UnPack());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == 1)
        {
            tensor->data_type = firstType;
        }
        else if(tensor->uid == 2)
        {
            tensor->data_type = secondType;
        }
    }
    for(const auto& node : graphT->nodes)
    {
        node->compute_data_type = computeType;
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder;
}

} // namespace

// =============================================================
// Test GpuResampleFwdPlan
// =============================================================

TEST(TestGpuResampleFwdPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuResampleFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder floatPlanBuilder;
    EXPECT_TRUE(floatPlanBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuResampleFwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph();

    const GpuResampleFwdPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged
        = hipdnn_integration_tests::test_utils::markFirstTensorRagged(builder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuResampleFwdPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableFalseWhenOutputTensorMissing)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->y_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

// The builder asks the shared rule; the rule's own contract is tested with the rule, and
// TestGpuResampleDataTypeParity checks that both executors follow it.
TEST(TestGpuResampleFwdPlanBuilder, IsApplicableFollowsTheRule)
{
    const GpuResampleFwdPlanBuilder patient;

    const auto source = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    for(const auto& [x, y, compute] :
        {std::make_tuple(DataType::HALF, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT),
         std::make_tuple(DataType::FP8_E4M3, DataType::HALF, DataType::HALF)})
    {
        const auto builder = withTypes(source, x, y, compute);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << x << " " << y << " " << compute;
    }

    for(const auto& [x, y, compute] :
        {std::make_tuple(DataType::INT8, DataType::INT8, DataType::FLOAT),
         std::make_tuple(DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::INT32)})
    {
        const auto builder = withTypes(source, x, y, compute);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << x << " " << y << " " << compute;
    }
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableFalseForUnsupportedModes)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuResampleFwdPlanBuilder patient;

    auto nodeAttributes = const_cast<ResampleFwdAttributes*>(
        graph.getNode(0).attributes_as_ResampleFwdAttributes());
    EXPECT_NE(nodeAttributes, nullptr);
    ASSERT_TRUE(nodeAttributes->mutate_resample_mode(
        static_cast<ResampleMode>(99))); // Invalid resample mode

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    ASSERT_TRUE(nodeAttributes->mutate_resample_mode(ResampleMode::MAXPOOL));
    ASSERT_TRUE(
        nodeAttributes->mutate_padding_mode(static_cast<PaddingMode>(99))); // Invalid padding mode
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableWithAndWithoutIndexTensor)
{
    const GpuResampleFwdPlanBuilder patient;

    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    const auto builderWithIndex = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    const auto graphWithIndex = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builderWithIndex.GetBufferPointer(), builderWithIndex.GetSize());
    EXPECT_TRUE(patient.isApplicable(graphWithIndex.getNode(0), graphWithIndex.getTensorMap()));

    // The index tensor the node names must be in the graph
    auto tensorMapCopy = graphWithIndex.getTensorMap();
    const auto* nodeAttributes = graphWithIndex.getNode(0).attributes_as_ResampleFwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->index_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graphWithIndex.getNode(0), tensorMapCopy));
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableAcrossModesPaddingAndIndexPresence)
{
    const GpuResampleFwdPlanBuilder patient;

    for(const auto mode : {ResampleMode::MAXPOOL,
                           ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                           ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
        {
            for(const bool hasIndex : {false, true})
            {
                SCOPED_TRACE(testing::Message() << "mode=" << static_cast<int>(mode)
                                                << ", padding=" << static_cast<int>(paddingMode)
                                                << ", hasIndex=" << hasIndex);
                const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(
                    hasIndex, mode, paddingMode);
                const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                    builder.GetBufferPointer(), builder.GetSize());

                // Only max pooling produces an index.
                EXPECT_EQ(patient.isApplicable(graph.getNode(0), graph.getTensorMap()),
                          !hasIndex || mode == ResampleMode::MAXPOOL);
            }
        }
    }

    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    auto tensorMap = graph.getTensorMap();
    tensorMap[nodeAttributes->index_tensor_uid().value()]
        = tensorMap.at(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMap));
}

TEST(TestGpuResampleFwdPlanBuilder, IsApplicableValidatesGenerateIndexAndGeometry)
{
    const GpuResampleFwdPlanBuilder patient;

    // generate_index = false with index present -> declined
    {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        spec.generateIndex = false;
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // generate_index = true without index -> declined
    {
        auto spec = ResampleFwdGraphSpec::packed(
            ResampleMode::MAXPOOL, {1, 2, 4, 4}, {2, 2}, {2, 2}, {0, 0}, DataType::FLOAT);
        spec.generateIndex = true;
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // generate_index = nullopt with index present -> accepted for MAXPOOL
    {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        spec.generateIndex = std::nullopt;
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // 1D spatial (rank 3) -> accepted
    {
        auto spec = ResampleFwdGraphSpec::packed(
            ResampleMode::MAXPOOL, {1, 2, 5}, {3}, {2}, {0}, DataType::FLOAT, DataType::INT32);
        spec.postPadding = {1};
        spec.y.dims = {1, 2, 2};
        spec.y.strides = {4, 2, 1};
        spec.index->dims = {1, 2, 2};
        spec.index->strides = {4, 2, 1};
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Invalid post_padding (>= window) and yDims mismatch -> declined
    {
        auto spec = ResampleFwdGraphSpec::packed(
            ResampleMode::MAXPOOL, {1, 2, 4, 4}, {2, 2}, {2, 2}, {0, 0}, DataType::FLOAT);
        spec.postPadding = {2, 0};
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    {
        auto spec = ResampleFwdGraphSpec::packed(
            ResampleMode::MAXPOOL, {1, 2, 4, 4}, {2, 2}, {2, 2}, {0, 0}, DataType::FLOAT);
        spec.y.dims = {1, 2, 3, 2};
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto computeTypeBuilder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph();
    auto computeTypeGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        computeTypeBuilder.GetBufferPointer(), computeTypeBuilder.GetSize());
    // NOLINTEND(misc-const-correctness)
    auto* node = const_cast<Node*>(&computeTypeGraph.getNode(0));
    ASSERT_TRUE(node->mutate_compute_data_type(DataType::INT32));
    EXPECT_FALSE(
        patient.isApplicable(computeTypeGraph.getNode(0), computeTypeGraph.getTensorMap()));
}

// =============================================================
// Test GpuResampleBwdPlan
// =============================================================

TEST(TestGpuResampleBwdPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuResampleBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder floatPlanBuilder;
    EXPECT_TRUE(floatPlanBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->dy_tensor_uid());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuResampleBwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();

    const GpuResampleBwdPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged
        = hipdnn_integration_tests::test_utils::markFirstTensorRagged(builder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuResampleBwdPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableFalseWhenInputTensorMissing)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->dy_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));

    auto tensorMapWithoutDx = graph.getTensorMap();
    tensorMapWithoutDx.erase(nodeAttributes->dx_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapWithoutDx));
}

TEST(TestGpuResampleFwdPlanBuilder, IsNotApplicableForRuntimePassByValueOperand)
{
    for(const bool hasIndex : {false, true})
    {
        const auto uidOf = [](const ResampleFwdAttributes& attributes, int operand) {
            switch(operand)
            {
            case 0:
                return attributes.x_tensor_uid();
            case 1:
                return attributes.y_tensor_uid();
            default:
                return attributes.index_tensor_uid().value();
            }
        };

        for(int operand = 0; operand < (hasIndex ? 3 : 2); ++operand)
        {
            SCOPED_TRACE(testing::Message() << "operand=" << operand << ", hasIndex=" << hasIndex);
            const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(hasIndex);
            const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                builder.GetBufferPointer(), builder.GetSize());
            const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
            ASSERT_NE(nodeAttributes, nullptr);

            const GpuResampleFwdPlanBuilder patient;
            ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

            const auto marked = markTensorRuntimePassByValue(builder.GetBufferPointer(),
                                                             uidOf(*nodeAttributes, operand));
            const auto markedGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                marked.data(), marked.size());
            EXPECT_FALSE(patient.isApplicable(markedGraph.getNode(0), markedGraph.getTensorMap()));
        }
    }
}

TEST(TestGpuResampleBwdPlanBuilder, IsNotApplicableForRuntimePassByValueOperand)
{
    const GpuResampleBwdPlanBuilder patient;

    for(int operand = 0; operand < 3; ++operand)
    {
        SCOPED_TRACE(testing::Message() << "operand=" << operand);
        const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
        ASSERT_NE(nodeAttributes, nullptr);
        ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

        int64_t uid = nodeAttributes->dy_tensor_uid();
        if(operand == 1)
        {
            uid = nodeAttributes->dx_tensor_uid();
        }
        else if(operand == 2)
        {
            uid = nodeAttributes->index_tensor_uid().value();
        }
        const auto marked = markTensorRuntimePassByValue(builder.GetBufferPointer(), uid);
        const auto markedGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            marked.data(), marked.size());
        EXPECT_FALSE(patient.isApplicable(markedGraph.getNode(0), markedGraph.getTensorMap()));
    }
}

TEST(TestGpuResampleFwdPlanBuilder, IsNotApplicableForBakedPassByValueOperand)
{
    for(const bool hasIndex : {false, true})
    {
        const auto uidOf = [](const ResampleFwdAttributes& attributes, int operand) {
            switch(operand)
            {
            case 0:
                return attributes.x_tensor_uid();
            case 1:
                return attributes.y_tensor_uid();
            default:
                return attributes.index_tensor_uid().value();
            }
        };

        for(int operand = 0; operand < (hasIndex ? 3 : 2); ++operand)
        {
            SCOPED_TRACE(testing::Message() << "operand=" << operand << ", hasIndex=" << hasIndex);
            const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(hasIndex);
            const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                builder.GetBufferPointer(), builder.GetSize());
            const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
            ASSERT_NE(nodeAttributes, nullptr);

            const GpuResampleFwdPlanBuilder patient;
            ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

            const auto marked = markTensorBakedPassByValue(builder.GetBufferPointer(),
                                                           uidOf(*nodeAttributes, operand));
            const auto markedGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                marked.data(), marked.size());
            EXPECT_FALSE(patient.isApplicable(markedGraph.getNode(0), markedGraph.getTensorMap()));
        }
    }
}

TEST(TestGpuResampleBwdPlanBuilder, IsNotApplicableForBakedPassByValueOperand)
{
    const GpuResampleBwdPlanBuilder patient;

    for(int operand = 0; operand < 3; ++operand)
    {
        SCOPED_TRACE(testing::Message() << "operand=" << operand);
        const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
        ASSERT_NE(nodeAttributes, nullptr);
        ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

        int64_t uid = nodeAttributes->dy_tensor_uid();
        if(operand == 1)
        {
            uid = nodeAttributes->dx_tensor_uid();
        }
        else if(operand == 2)
        {
            uid = nodeAttributes->index_tensor_uid().value();
        }
        const auto marked = markTensorBakedPassByValue(builder.GetBufferPointer(), uid);
        const auto markedGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            marked.data(), marked.size());
        EXPECT_FALSE(patient.isApplicable(markedGraph.getNode(0), markedGraph.getTensorMap()));
    }
}

TEST(TestGpuResampleFwdPlanBuilder, EnforcesSpatialElementLimitForMaxPoolingWithIndex)
{
    const GpuResampleFwdPlanBuilder patient;

    const auto check = [&](const std::vector<int64_t>& xDims,
                           const std::vector<int64_t>& window,
                           const std::vector<int64_t>& yDims,
                           ResampleMode mode,
                           bool withIndex,
                           bool expectedApplicable) {
        auto spec = ResampleFwdGraphSpec::packed(
            mode,
            xDims,
            window,
            std::vector<int64_t>(window.size(), 1),
            std::vector<int64_t>(window.size(), 0),
            DataType::FLOAT,
            withIndex ? std::optional<DataType>(DataType::INT32) : std::nullopt);
        spec.y.dims = yDims;
        spec.y.strides = generateStrides(yDims);
        if(withIndex)
        {
            spec.index->dims = yDims;
            spec.index->strides = spec.y.strides;
        }
        const auto builder = createResampleFwdGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_EQ(patient.isApplicable(graph.getNode(0), graph.getTensorMap()), expectedApplicable);
    };

    check({1, 1, 2147483647}, {2147483647}, {1, 1, 1}, ResampleMode::MAXPOOL, true, true);
    check({1, 1, 2147483648}, {2147483648}, {1, 1, 1}, ResampleMode::MAXPOOL, true, false);
    check({1, 1, 65536, 32768}, {65536, 32768}, {1, 1, 1, 1}, ResampleMode::MAXPOOL, true, false);
    check({1, 1, 2147483648}, {2147483648}, {1, 1, 1}, ResampleMode::MAXPOOL, false, true);
    check({1, 1, 65536, 32768},
          {65536, 32768},
          {1, 1, 1, 1},
          ResampleMode::AVGPOOL_INCLUDE_PADDING,
          false,
          true);
}

TEST(TestGpuResampleBwdPlanBuilder, EnforcesSpatialElementLimitForMaxPoolingWithIndex)
{
    const GpuResampleBwdPlanBuilder patient;

    const auto check = [&](const std::vector<int64_t>& dxDims,
                           const std::vector<int64_t>& window,
                           const std::vector<int64_t>& dyDims,
                           ResampleMode mode,
                           bool withIndex,
                           bool expectedApplicable) {
        const auto source = createValidResampleBwdGraph(withIndex, mode);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = dyDims;
        graphT->tensors[0]->strides = generateStrides(dyDims);
        graphT->tensors[1]->dims = dxDims;
        graphT->tensors[1]->strides = generateStrides(dxDims);
        if(withIndex)
        {
            graphT->tensors[2]->dims = dyDims;
            graphT->tensors[2]->strides = graphT->tensors[0]->strides;
        }
        auto* attrs = graphT->nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding = std::vector<int64_t>(window.size(), 0);
        attrs->post_padding = std::vector<int64_t>(window.size(), 0);
        attrs->stride = std::vector<int64_t>(window.size(), 1);
        attrs->window = window;

        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(patient.isApplicable(graph.getNode(0), graph.getTensorMap()), expectedApplicable);
    };

    check({1, 1, 2147483647}, {2147483647}, {1, 1, 1}, ResampleMode::MAXPOOL, true, true);
    check({1, 1, 2147483648}, {2147483648}, {1, 1, 1}, ResampleMode::MAXPOOL, true, false);
    check({1, 1, 65536, 32768}, {65536, 32768}, {1, 1, 1, 1}, ResampleMode::MAXPOOL, true, false);
    check({1, 1, 2147483648},
          {2147483648},
          {1, 1, 1},
          ResampleMode::AVGPOOL_INCLUDE_PADDING,
          false,
          true);
    check({1, 1, 65536, 32768},
          {65536, 32768},
          {1, 1, 1, 1},
          ResampleMode::AVGPOOL_INCLUDE_PADDING,
          false,
          true);
}

// The builder asks the shared rule; the rule's own contract is tested with the rule, and
// TestGpuResampleDataTypeParity checks that both executors follow it.
TEST(TestGpuResampleBwdPlanBuilder, IsApplicableFollowsTheRule)
{
    const GpuResampleBwdPlanBuilder patient;

    const auto source = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    for(const auto& [dy, dx, compute] :
        {std::make_tuple(DataType::HALF, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT),
         std::make_tuple(DataType::FP8_E4M3, DataType::HALF, DataType::HALF)})
    {
        const auto builder = withTypes(source, dy, dx, compute);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << dy << " " << dx << " " << compute;
    }

    for(const auto& [dy, dx, compute] :
        {std::make_tuple(DataType::INT8, DataType::INT8, DataType::FLOAT),
         std::make_tuple(DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::INT32)})
    {
        const auto builder = withTypes(source, dy, dx, compute);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << dy << " " << dx << " " << compute;
    }
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableFalseForUnsupportedModes)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuResampleBwdPlanBuilder patient;

    auto nodeAttributes = const_cast<ResampleBwdAttributes*>(
        graph.getNode(0).attributes_as_ResampleBwdAttributes());
    EXPECT_NE(nodeAttributes, nullptr);
    ASSERT_TRUE(nodeAttributes->mutate_resample_mode(
        static_cast<ResampleMode>(99))); // Invalid resample mode

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    ASSERT_TRUE(nodeAttributes->mutate_resample_mode(ResampleMode::MAXPOOL));
    ASSERT_TRUE(
        nodeAttributes->mutate_padding_mode(static_cast<PaddingMode>(99))); // Invalid padding mode
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableOnlyForMaxpoolWithIndexTensor)
{
    const GpuResampleBwdPlanBuilder patient;

    const auto maxpoolWithIndex
        = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        maxpoolWithIndex.GetBufferPointer(), maxpoolWithIndex.GetSize());
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Max pooling without the index tensor the forward pass wrote
    const auto maxpoolWithoutIndex
        = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(false, ResampleMode::MAXPOOL);
    const auto graphWithoutIndex = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        maxpoolWithoutIndex.GetBufferPointer(), maxpoolWithoutIndex.GetSize());
    EXPECT_FALSE(
        patient.isApplicable(graphWithoutIndex.getNode(0), graphWithoutIndex.getTensorMap()));

    // Average pooling takes no index tensor
    const auto avgWithIndex = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(
        true, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    const auto avgGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        avgWithIndex.GetBufferPointer(), avgWithIndex.GetSize());
    EXPECT_FALSE(patient.isApplicable(avgGraph.getNode(0), avgGraph.getTensorMap()));

    // The index tensor the node names must be in the graph
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->index_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableAcrossModesPaddingAndIndexPresence)
{
    const GpuResampleBwdPlanBuilder patient;

    for(const auto mode : {ResampleMode::MAXPOOL,
                           ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                           ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
        {
            for(const bool hasIndex : {false, true})
            {
                SCOPED_TRACE(testing::Message() << "mode=" << static_cast<int>(mode)
                                                << ", padding=" << static_cast<int>(paddingMode)
                                                << ", hasIndex=" << hasIndex);
                // NOLINTBEGIN(misc-const-correctness) written through const_cast below
                auto builder
                    = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(hasIndex, mode);
                auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
                    builder.GetBufferPointer(), builder.GetSize());
                // NOLINTEND(misc-const-correctness)
                auto* nodeAttributes = const_cast<ResampleBwdAttributes*>(
                    graph.getNode(0).attributes_as_ResampleBwdAttributes());
                ASSERT_NE(nodeAttributes, nullptr);
                ASSERT_TRUE(nodeAttributes->mutate_padding_mode(paddingMode));

                // Max pooling needs the index tensor; average pooling takes none.
                EXPECT_EQ(patient.isApplicable(graph.getNode(0), graph.getTensorMap()),
                          hasIndex == (mode == ResampleMode::MAXPOOL));
            }
        }
    }

    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    auto tensorMap = graph.getTensorMap();
    tensorMap[nodeAttributes->index_tensor_uid().value()]
        = tensorMap.at(nodeAttributes->dy_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMap));

    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto computeTypeBuilder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(
        false, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    auto computeTypeGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        computeTypeBuilder.GetBufferPointer(), computeTypeBuilder.GetSize());
    // NOLINTEND(misc-const-correctness)
    auto* node = const_cast<Node*>(&computeTypeGraph.getNode(0));
    ASSERT_TRUE(node->mutate_compute_data_type(DataType::INT32));
    EXPECT_FALSE(
        patient.isApplicable(computeTypeGraph.getNode(0), computeTypeGraph.getTensorMap()));
}

namespace
{

constexpr unsigned int RESAMPLE_TEST_SEED = 42;
constexpr int64_t RESAMPLE_FIRST_UID = 1;
constexpr int64_t RESAMPLE_SECOND_UID = 2;
constexpr int64_t RESAMPLE_INDEX_UID = 3;

// Geometry shared by both directions. The big tensor is x (forward) or dx (backward);
// the small one is y (forward) or dy (backward), and the index tensor shares its shape.
struct ResampleProblem
{
    std::vector<int64_t> bigDims;
    std::vector<int64_t> bigStrides;
    std::vector<int64_t> smallDims;
    std::vector<int64_t> smallStrides;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    ResampleMode resampleMode = ResampleMode::NOT_SET;
    PaddingMode paddingMode = PaddingMode::PADDING_NOT_SET;
    bool hasIndex = false;
};

ResampleProblem makeResampleProblem(const std::vector<int64_t>& bigDims,
                                    const TensorLayout& layout,
                                    const std::vector<int64_t>& prePadding,
                                    const std::vector<int64_t>& postPadding,
                                    const std::vector<int64_t>& stride,
                                    const std::vector<int64_t>& window,
                                    ResampleMode resampleMode,
                                    PaddingMode paddingMode,
                                    bool withIndex)
{
    ResampleProblem problem;
    problem.bigDims = bigDims;
    problem.smallDims = {bigDims[0], bigDims[1]};
    for(size_t i = 0; i < prePadding.size(); ++i)
    {
        const int64_t paddedDim = bigDims[i + 2] + prePadding[i] + postPadding[i];
        problem.smallDims.push_back((paddedDim - window[i]) / stride[i] + 1);
    }
    problem.bigStrides = generateStrides(problem.bigDims, layout.strideOrder);
    problem.smallStrides = generateStrides(problem.smallDims, layout.strideOrder);
    problem.prePadding = prePadding;
    problem.postPadding = postPadding;
    problem.stride = stride;
    problem.window = window;
    problem.resampleMode = resampleMode;
    problem.paddingMode = paddingMode;
    problem.hasIndex = withIndex && resampleMode == ResampleMode::MAXPOOL;
    return problem;
}

// Forward is x (first, big) -> y (second, small); backward is dy (first, small) -> dx
// (second, big). The tensor uids are RESAMPLE_{FIRST,SECOND,INDEX}_UID.
flatbuffers::FlatBufferBuilder buildResampleGraph(const ResampleProblem& problem,
                                                  bool isForward,
                                                  DataType bigType,
                                                  DataType smallType,
                                                  DataType computeType,
                                                  DataType indexType)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    if(isForward)
    {
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, RESAMPLE_FIRST_UID, "x", bigType, &problem.bigStrides, &problem.bigDims));
        tensorAttributes.push_back(CreateTensorAttributesDirect(builder,
                                                                RESAMPLE_SECOND_UID,
                                                                "y",
                                                                smallType,
                                                                &problem.smallStrides,
                                                                &problem.smallDims));
    }
    else
    {
        tensorAttributes.push_back(CreateTensorAttributesDirect(builder,
                                                                RESAMPLE_FIRST_UID,
                                                                "dy",
                                                                smallType,
                                                                &problem.smallStrides,
                                                                &problem.smallDims));
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, RESAMPLE_SECOND_UID, "dx", bigType, &problem.bigStrides, &problem.bigDims));
    }

    ::flatbuffers::Optional<int64_t> indexUid = ::flatbuffers::nullopt;
    if(problem.hasIndex)
    {
        indexUid = RESAMPLE_INDEX_UID;
        tensorAttributes.push_back(CreateTensorAttributesDirect(builder,
                                                                RESAMPLE_INDEX_UID,
                                                                "index",
                                                                indexType,
                                                                &problem.smallStrides,
                                                                &problem.smallDims));
    }

    ::flatbuffers::Offset<void> attributes;
    if(isForward)
    {
        attributes = CreateResampleFwdAttributesDirect(builder,
                                                       RESAMPLE_FIRST_UID,
                                                       RESAMPLE_SECOND_UID,
                                                       indexUid,
                                                       &problem.prePadding,
                                                       &problem.postPadding,
                                                       &problem.stride,
                                                       &problem.window,
                                                       problem.resampleMode,
                                                       problem.paddingMode,
                                                       problem.hasIndex
                                                           ? ::flatbuffers::Optional<bool>(true)
                                                           : ::flatbuffers::nullopt)
                         .Union();
    }
    else
    {
        attributes = CreateResampleBwdAttributesDirect(builder,
                                                       RESAMPLE_FIRST_UID,
                                                       RESAMPLE_SECOND_UID,
                                                       indexUid,
                                                       &problem.prePadding,
                                                       &problem.postPadding,
                                                       &problem.stride,
                                                       &problem.window,
                                                       problem.resampleMode,
                                                       problem.paddingMode)
                         .Union();
    }

    std::vector<::flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     isForward ? "resample_fwd" : "resample_bwd",
                                     computeType,
                                     isForward ? NodeAttributes::ResampleFwdAttributes
                                               : NodeAttributes::ResampleBwdAttributes,
                                     attributes));

    builder.Finish(CreateGraphDirect(
        builder, "test", computeType, DataType::FLOAT, DataType::FLOAT, &tensorAttributes, &nodes));
    return builder;
}

template <typename T>
void expectTensorsNear(Tensor<T>& gpuTensor, Tensor<T>& cpuTensor, const char* name)
{
    const float tolerance = resample::getTolerance<T>();
    const auto* gpuData = static_cast<const T*>(gpuTensor.rawHostData());
    const auto* cpuData = static_cast<const T*>(cpuTensor.rawHostData());
    for(size_t i = 0; i < cpuTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuData[i]), static_cast<float>(cpuData[i]), tolerance)
            << "Mismatch in " << name << " at index " << i;
    }
}

template <typename T>
void expectTensorsEqual(Tensor<T>& gpuTensor, Tensor<T>& cpuTensor, const char* name)
{
    const auto* gpuData = static_cast<const T*>(gpuTensor.rawHostData());
    const auto* cpuData = static_cast<const T*>(cpuTensor.rawHostData());
    for(size_t i = 0; i < cpuTensor.elementCount(); ++i)
    {
        EXPECT_EQ(gpuData[i], cpuData[i]) << "Mismatch in " << name << " at index " << i;
    }
}

template <typename XType, typename YType, typename ComputeType, typename IndexType>
void runResampleFwdPlanExecuteVsCpuRef(const std::vector<int64_t>& xDims,
                                       const TensorLayout& layout,
                                       const std::vector<int64_t>& prePadding,
                                       const std::vector<int64_t>& postPadding,
                                       const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& window,
                                       ResampleMode resampleMode,
                                       PaddingMode paddingMode,
                                       bool withIndex = true)
{
    constexpr int64_t X_UID = RESAMPLE_FIRST_UID;
    constexpr int64_t Y_UID = RESAMPLE_SECOND_UID;
    constexpr int64_t INDEX_UID = RESAMPLE_INDEX_UID;

    const auto problem = makeResampleProblem(xDims,
                                             layout,
                                             prePadding,
                                             postPadding,
                                             stride,
                                             window,
                                             resampleMode,
                                             paddingMode,
                                             withIndex);
    const bool hasIndex = problem.hasIndex;
    const auto& yDims = problem.smallDims;
    const auto& xStrides = problem.bigStrides;
    const auto& yStrides = problem.smallStrides;

    const auto builder = buildResampleGraph(problem,
                                            /*isForward=*/true,
                                            nativeTypeToDataType<XType>(),
                                            nativeTypeToDataType<YType>(),
                                            nativeTypeToDataType<ComputeType>(),
                                            nativeTypeToDataType<IndexType>());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleFwdAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    GpuResampleFwdParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                prePadding,
                                postPadding,
                                stride,
                                window,
                                nodeAttributes->resample_mode(),
                                nodeAttributes->padding_mode(),
                                hasIndex ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                         : nullptr,
                                nativeTypeToDataType<ComputeType>());
    GpuResampleFwdPlan gpuPlan(std::move(params));

    Tensor<XType> xTensor(xDims, xStrides);
    Tensor<YType> cpuY(yDims, yStrides);
    Tensor<YType> gpuY(yDims, yStrides);
    Tensor<IndexType> cpuIndex(yDims, yStrides);
    Tensor<IndexType> gpuIndex(yDims, yStrides);

    fillWithRandomValues(
        xTensor, static_cast<XType>(-1.0f), static_cast<XType>(1.0f), RESAMPLE_TEST_SEED);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    if(hasIndex)
    {
        gpuVariantPack[INDEX_UID] = gpuIndex.rawDeviceData();
    }
    gpuPlan.execute(gpuVariantPack);
    gpuY.markDeviceModified();
    if(hasIndex)
    {
        gpuIndex.markDeviceModified();
    }

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = xTensor.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();
    if(hasIndex)
    {
        cpuVariantPack[INDEX_UID] = cpuIndex.rawHostData();
    }

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();
    if(hasIndex)
    {
        cpuIndex.markHostModified();
    }

    expectTensorsNear(gpuY, cpuY, "y");
    if(hasIndex)
    {
        expectTensorsEqual(gpuIndex, cpuIndex, "index");
    }
}

template <typename DyType, typename DxType, typename ComputeType, typename IndexType>
void runResampleBwdPlanExecuteVsCpuRef(const std::vector<int64_t>& dxDims,
                                       const TensorLayout& layout,
                                       const std::vector<int64_t>& prePadding,
                                       const std::vector<int64_t>& postPadding,
                                       const std::vector<int64_t>& stride,
                                       const std::vector<int64_t>& window,
                                       ResampleMode resampleMode,
                                       PaddingMode paddingMode)
{
    constexpr int64_t DY_UID = RESAMPLE_FIRST_UID;
    constexpr int64_t DX_UID = RESAMPLE_SECOND_UID;
    constexpr int64_t INDEX_UID = RESAMPLE_INDEX_UID;

    const auto problem = makeResampleProblem(dxDims,
                                             layout,
                                             prePadding,
                                             postPadding,
                                             stride,
                                             window,
                                             resampleMode,
                                             paddingMode,
                                             /*withIndex=*/true);
    const bool hasIndex = problem.hasIndex;
    const auto& dyDims = problem.smallDims;
    const auto& dxStrides = problem.bigStrides;
    const auto& dyStrides = problem.smallStrides;

    const auto builder = buildResampleGraph(problem,
                                            /*isForward=*/false,
                                            nativeTypeToDataType<DxType>(),
                                            nativeTypeToDataType<DyType>(),
                                            nativeTypeToDataType<ComputeType>(),
                                            nativeTypeToDataType<IndexType>());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto* nodeAttributes = graph.getNode(0).attributes_as_ResampleBwdAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    GpuResampleBwdParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                prePadding,
                                postPadding,
                                stride,
                                window,
                                nodeAttributes->resample_mode(),
                                nodeAttributes->padding_mode(),
                                hasIndex ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                         : nullptr,
                                nativeTypeToDataType<ComputeType>());
    GpuResampleBwdPlan gpuPlan(std::move(params));

    Tensor<DyType> dyTensor(dyDims, dyStrides);
    Tensor<DxType> cpuDx(dxDims, dxStrides);
    Tensor<DxType> gpuDx(dxDims, dxStrides);
    Tensor<IndexType> indexTensor(dyDims, dyStrides);

    fillWithRandomValues(
        dyTensor, static_cast<DyType>(-1.0f), static_cast<DyType>(1.0f), RESAMPLE_TEST_SEED);

    // Compute sensible index tensor values using CPU reference
    if(hasIndex)
    {
        Tensor<float> xTensor(dxDims, dxStrides);
        Tensor<float> yTensor(dyDims, dyStrides);
        fillWithRandomValues(xTensor, -1.0f, 1.0f, RESAMPLE_TEST_SEED + 1);
        xTensor.memory().hostData();

        CpuFpReferenceResampleFwd::forward<float, float, float, IndexType>(
            xTensor, yTensor, prePadding, stride, window, resampleMode, paddingMode, &indexTensor);
        indexTensor.markHostModified();
    }

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[DY_UID] = dyTensor.rawDeviceData();
    gpuVariantPack[DX_UID] = gpuDx.rawDeviceData();
    if(hasIndex)
    {
        gpuVariantPack[INDEX_UID] = indexTensor.rawDeviceData();
    }
    gpuPlan.execute(gpuVariantPack);
    gpuDx.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[DY_UID] = dyTensor.rawHostData();
    cpuVariantPack[DX_UID] = cpuDx.rawHostData();
    if(hasIndex)
    {
        cpuVariantPack[INDEX_UID] = indexTensor.rawHostData();
    }

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuDx.markHostModified();

    expectTensorsNear(gpuDx, cpuDx, "dx");
}

template <typename T>
void runResamplePlanExecuteForType(const TensorLayout& layout, bool isForward)
{
    for(const auto resampleMode : {ResampleMode::MAXPOOL,
                                   ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                   ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
        {
            if(isForward)
            {
                runResampleFwdPlanExecuteVsCpuRef<T, T, float, int32_t>({2, 3, 14, 14},
                                                                        layout,
                                                                        {2, 1},
                                                                        {1, 2},
                                                                        {2, 2},
                                                                        {3, 3},
                                                                        resampleMode,
                                                                        paddingMode);
            }
            else
            {
                runResampleBwdPlanExecuteVsCpuRef<T, T, float, int32_t>({2, 3, 14, 14},
                                                                        layout,
                                                                        {2, 1},
                                                                        {1, 2},
                                                                        {2, 2},
                                                                        {3, 3},
                                                                        resampleMode,
                                                                        paddingMode);
            }
        }
    }
}

} // namespace

class TestGpuResamplePlanExecutionDevice
    : public testing::TestWithParam<std::tuple<DataType, bool, bool>>
{
};

TEST_P(TestGpuResamplePlanExecutionDevice, MatchesCpuReference)
{
    SKIP_IF_NO_DEVICES();

    const auto [dataType, isNhwc, isForward] = GetParam();
    const auto& layout = isNhwc ? TensorLayout::NHWC : TensorLayout::NCHW;

    switch(dataType)
    {
    case DataType::FLOAT:
        runResamplePlanExecuteForType<float>(layout, isForward);
        break;
    default:
        FAIL() << "Unsupported resample test data type: " << static_cast<int>(dataType);
    }
}

// Layout and direction over the full set of modes and paddings. The other storage and compute
// types are covered by TestGpuResampleDataTypeAgreementDevice.
INSTANTIATE_TEST_SUITE_P(DataTypeLayoutAndDirection,
                         TestGpuResamplePlanExecutionDevice,
                         testing::Combine(testing::Values(DataType::FLOAT),
                                          testing::Bool(),
                                          testing::Bool()));

namespace
{

struct ResampleGeometryCase
{
    std::string name;
    std::vector<int64_t> dims;
    TensorLayout layout;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
};

const std::vector<ResampleGeometryCase>& resampleGeometryCases()
{
    static const std::vector<ResampleGeometryCase> s_cases{
        {"Ncl1d", {1, 2, 9}, TensorLayout::NCL, {1}, {2}, {2}, {4}},
        {"Nlc1d", {1, 2, 9}, TensorLayout::NLC, {1}, {2}, {2}, {4}},
        {"Ncdhw3d",
         {1, 2, 6, 7, 8},
         TensorLayout::NCDHW,
         {1, 0, 1},
         {0, 1, 0},
         {2, 2, 2},
         {3, 2, 3}},
        {"Ndhwc3d",
         {1, 2, 6, 7, 8},
         TensorLayout::NDHWC,
         {1, 0, 1},
         {0, 1, 0},
         {2, 2, 2},
         {3, 2, 3}},
        {"StrideEqualsWindow", {1, 2, 8, 8}, TensorLayout::NCHW, {0, 0}, {0, 0}, {2, 2}, {2, 2}},
        {"WindowOfOne", {1, 2, 5, 5}, TensorLayout::NHWC, {0, 0}, {0, 0}, {1, 1}, {1, 1}},
        {"SizeOneSpatialDim", {1, 2, 1, 5}, TensorLayout::NCHW, {0, 1}, {0, 1}, {1, 1}, {1, 3}},
    };
    return s_cases;
}

} // namespace

class TestGpuResamplePlanGeometryDevice : public testing::TestWithParam<ResampleGeometryCase>
{
};

TEST_P(TestGpuResamplePlanGeometryDevice, FwdMatchesCpuReference)
{
    SKIP_IF_NO_DEVICES();

    const auto& geometry = GetParam();
    for(const auto resampleMode : {ResampleMode::MAXPOOL,
                                   ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                   ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
        {
            runResampleFwdPlanExecuteVsCpuRef<float, float, float, int32_t>(geometry.dims,
                                                                            geometry.layout,
                                                                            geometry.prePadding,
                                                                            geometry.postPadding,
                                                                            geometry.stride,
                                                                            geometry.window,
                                                                            resampleMode,
                                                                            paddingMode);
        }
    }
}

TEST_P(TestGpuResamplePlanGeometryDevice, BwdMatchesCpuReference)
{
    SKIP_IF_NO_DEVICES();

    const auto& geometry = GetParam();
    for(const auto resampleMode : {ResampleMode::MAXPOOL,
                                   ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                   ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
        {
            runResampleBwdPlanExecuteVsCpuRef<float, float, float, int32_t>(geometry.dims,
                                                                            geometry.layout,
                                                                            geometry.prePadding,
                                                                            geometry.postPadding,
                                                                            geometry.stride,
                                                                            geometry.window,
                                                                            resampleMode,
                                                                            paddingMode);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Geometries,
                         TestGpuResamplePlanGeometryDevice,
                         testing::ValuesIn(resampleGeometryCases()),
                         [](const testing::TestParamInfo<ResampleGeometryCase>& info) {
                             return info.param.name;
                         });

TEST(TestGpuResampleFwdPlanNoIndexDevice, MaxpoolWithoutIndexMatchesCpuReference)
{
    SKIP_IF_NO_DEVICES();

    for(const auto paddingMode : {PaddingMode::ZERO_PAD, PaddingMode::NEG_INF_PAD})
    {
        runResampleFwdPlanExecuteVsCpuRef<float, float, float, int32_t>({2, 3, 14, 14},
                                                                        TensorLayout::NCHW,
                                                                        {2, 1},
                                                                        {1, 2},
                                                                        {2, 2},
                                                                        {3, 3},
                                                                        ResampleMode::MAXPOOL,
                                                                        paddingMode,
                                                                        /*withIndex=*/false);
    }
}

namespace
{

// Asymmetric padding and stride != window, so swapped arguments change the result.
ResampleProblem makeAsymmetricResampleProblem(ResampleMode resampleMode)
{
    return makeResampleProblem({1, 2, 9, 9},
                               TensorLayout::NCHW,
                               {2, 1},
                               {1, 2},
                               {2, 3},
                               {3, 2},
                               resampleMode,
                               PaddingMode::NEG_INF_PAD,
                               /*withIndex=*/true);
}

void expectParamsMatchProblem(const GpuResampleParams& params,
                              const ResampleProblem& problem,
                              bool isForward)
{
    // The input tensor is x for forward and dy for backward.
    EXPECT_EQ(params.inputTensor.uid, RESAMPLE_FIRST_UID);
    EXPECT_EQ(params.outputTensor.uid, RESAMPLE_SECOND_UID);
    EXPECT_EQ(params.inputTensor.dims, isForward ? problem.bigDims : problem.smallDims);
    EXPECT_EQ(params.outputTensor.dims, isForward ? problem.smallDims : problem.bigDims);
    EXPECT_EQ(params.prePadding, problem.prePadding);
    EXPECT_EQ(params.postPadding, problem.postPadding);
    EXPECT_EQ(params.stride, problem.stride);
    EXPECT_EQ(params.window, problem.window);
    EXPECT_EQ(params.resampleMode, problem.resampleMode);
    EXPECT_EQ(params.paddingMode, problem.paddingMode);

    ASSERT_EQ(params.indexTensor.has_value(), problem.hasIndex);
    if(problem.hasIndex)
    {
        EXPECT_EQ(params.indexTensor->uid, RESAMPLE_INDEX_UID);
        EXPECT_EQ(params.indexTensor->dims, problem.smallDims);
    }
}

} // namespace

TEST(TestGpuResampleFwdPlanBuilder, BuildNodePlanForwardsAttributesWithIndex)
{
    const auto problem = makeAsymmetricResampleProblem(ResampleMode::MAXPOOL);
    ASSERT_TRUE(problem.hasIndex);
    const auto builder = buildResampleGraph(
        problem, true, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));
    const auto* typedPlan = dynamic_cast<const GpuResampleFwdPlan*>(plan.get());
    ASSERT_NE(typedPlan, nullptr);
    expectParamsMatchProblem(typedPlan->params(), problem, /*isForward=*/true);
}

TEST(TestGpuResampleFwdPlanBuilder, BuildNodePlanForwardsAttributesWithoutIndex)
{
    const auto problem = makeAsymmetricResampleProblem(ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    ASSERT_FALSE(problem.hasIndex);
    const auto builder = buildResampleGraph(
        problem, true, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::UNSET);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleFwdPlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));
    const auto* typedPlan = dynamic_cast<const GpuResampleFwdPlan*>(plan.get());
    ASSERT_NE(typedPlan, nullptr);
    expectParamsMatchProblem(typedPlan->params(), problem, /*isForward=*/true);
}

TEST(TestGpuResampleBwdPlanBuilder, BuildNodePlanForwardsAttributesWithIndex)
{
    const auto problem = makeAsymmetricResampleProblem(ResampleMode::MAXPOOL);
    ASSERT_TRUE(problem.hasIndex);
    const auto builder = buildResampleGraph(
        problem, false, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));
    const auto* typedPlan = dynamic_cast<const GpuResampleBwdPlan*>(plan.get());
    ASSERT_NE(typedPlan, nullptr);
    expectParamsMatchProblem(typedPlan->params(), problem, /*isForward=*/false);
}

TEST(TestGpuResampleBwdPlanBuilder, BuildNodePlanForwardsAttributesWithoutIndex)
{
    const auto problem = makeAsymmetricResampleProblem(ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    ASSERT_FALSE(problem.hasIndex);
    const auto builder = buildResampleGraph(
        problem, false, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::UNSET);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuResampleBwdPlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));
    const auto* typedPlan = dynamic_cast<const GpuResampleBwdPlan*>(plan.get());
    ASSERT_NE(typedPlan, nullptr);
    expectParamsMatchProblem(typedPlan->params(), problem, /*isForward=*/false);
}

TEST(TestGpuResampleBwdPlanBuilder, IsApplicableValidatesShapeAndRank)
{
    const GpuResampleBwdPlanBuilder patient;

    // 1D spatial (rank 3) accepted
    {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = {1, 2, 2};
        graphT->tensors[0]->strides = {4, 2, 1};
        graphT->tensors[1]->dims = {1, 2, 5};
        graphT->tensors[1]->strides = {10, 5, 1};
        graphT->tensors[2]->dims = {1, 2, 2};
        graphT->tensors[2]->strides = {4, 2, 1};
        auto* attrs = graphT->nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding = {0};
        attrs->post_padding = {1};
        attrs->stride = {2};
        attrs->window = {3};

        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Invalid post_padding (>= window) and dxDims mismatch declined
    {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->nodes[0]->attributes.AsResampleBwdAttributes()->post_padding = {2, 0};
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[1]->dims = {1, 1, 6, 4};
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestGpuResamplePlanArbitraryStrideDevice, MixedLayoutsAndIndependentIndexStridesMatchCpuRef)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> bigDims{2, 3, 6, 7};
    const std::vector<int64_t> smallDims{2, 3, 4, 4};
    const std::vector<int64_t> prePadding{1, 0};
    const std::vector<int64_t> postPadding{2, 2};
    const std::vector<int64_t> stride{2, 2};
    const std::vector<int64_t> window{3, 3};

    // Deliberately distinct stride orders for x/dx (Nchw), y/dy (Nhwc), and index (non-packed)
    const auto bigStrides = generateStrides(bigDims, TensorLayout::NCHW.strideOrder);
    const auto smallStrides = generateStrides(smallDims, TensorLayout::NHWC.strideOrder);
    const std::vector<int64_t> indexStrides{192, 64, 16, 2};

    // Forward MAXPOOL with independent index strides and asymmetric padding
    {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, RESAMPLE_FIRST_UID, "x", DataType::FLOAT, &bigStrides, &bigDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, RESAMPLE_SECOND_UID, "y", DataType::FLOAT, &smallStrides, &smallDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, RESAMPLE_INDEX_UID, "index", DataType::INT32, &indexStrides, &smallDims));
        const auto attrs = CreateResampleFwdAttributesDirect(builder,
                                                             RESAMPLE_FIRST_UID,
                                                             RESAMPLE_SECOND_UID,
                                                             RESAMPLE_INDEX_UID,
                                                             &prePadding,
                                                             &postPadding,
                                                             &stride,
                                                             &window,
                                                             ResampleMode::MAXPOOL,
                                                             PaddingMode::NEG_INF_PAD,
                                                             true);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "resample_fwd",
                                         DataType::FLOAT,
                                         NodeAttributes::ResampleFwdAttributes,
                                         attrs.Union()));
        builder.Finish(CreateGraphDirect(
            builder, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));

        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const GpuResampleFwdPlanBuilder planBuilder;
        ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
        const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

        Tensor<float> xTensor(bigDims, bigStrides);
        Tensor<float> cpuY(smallDims, smallStrides);
        Tensor<float> gpuY(smallDims, smallStrides);
        Tensor<int32_t> cpuIndex(smallDims, indexStrides);
        Tensor<int32_t> gpuIndex(smallDims, indexStrides);
        fillWithRandomValues(xTensor, -1.0f, 1.0f, RESAMPLE_TEST_SEED);

        gpuPlan->execute({{RESAMPLE_FIRST_UID, xTensor.rawDeviceData()},
                          {RESAMPLE_SECOND_UID, gpuY.rawDeviceData()},
                          {RESAMPLE_INDEX_UID, gpuIndex.rawDeviceData()}});
        gpuY.markDeviceModified();
        gpuIndex.markDeviceModified();

        const std::unordered_map<int64_t, void*> cpuPack{
            {RESAMPLE_FIRST_UID, xTensor.rawHostData()},
            {RESAMPLE_SECOND_UID, cpuY.rawHostData()},
            {RESAMPLE_INDEX_UID, cpuIndex.rawHostData()}};
        hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
        cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuPack);
        cpuY.markHostModified();
        cpuIndex.markHostModified();

        const hipdnn_gpu_ref::GpuFpReferenceValidation<float> fpValidator(
            resample::getTolerance<float>(), 0.0f);
        EXPECT_TRUE(fpValidator.allClose(cpuY, gpuY));
        const hipdnn_gpu_ref::GpuIntReferenceValidation<int32_t> intValidator;
        EXPECT_TRUE(intValidator.allClose(cpuIndex, gpuIndex));

        // Backward MAXPOOL consuming the independent-stride index tensor
        flatbuffers::FlatBufferBuilder bwdBuilder;
        std::vector<flatbuffers::Offset<TensorAttributes>> bwdTensors;
        bwdTensors.push_back(CreateTensorAttributesDirect(
            bwdBuilder, RESAMPLE_FIRST_UID, "dy", DataType::FLOAT, &smallStrides, &smallDims));
        bwdTensors.push_back(CreateTensorAttributesDirect(
            bwdBuilder, RESAMPLE_SECOND_UID, "dx", DataType::FLOAT, &bigStrides, &bigDims));
        bwdTensors.push_back(CreateTensorAttributesDirect(
            bwdBuilder, RESAMPLE_INDEX_UID, "index", DataType::INT32, &indexStrides, &smallDims));
        const auto bwdAttrs = CreateResampleBwdAttributesDirect(bwdBuilder,
                                                                RESAMPLE_FIRST_UID,
                                                                RESAMPLE_SECOND_UID,
                                                                RESAMPLE_INDEX_UID,
                                                                &prePadding,
                                                                &postPadding,
                                                                &stride,
                                                                &window,
                                                                ResampleMode::MAXPOOL,
                                                                PaddingMode::NEG_INF_PAD);
        std::vector<flatbuffers::Offset<Node>> bwdNodes;
        bwdNodes.push_back(CreateNodeDirect(bwdBuilder,
                                            "resample_bwd",
                                            DataType::FLOAT,
                                            NodeAttributes::ResampleBwdAttributes,
                                            bwdAttrs.Union()));
        bwdBuilder.Finish(CreateGraphDirect(bwdBuilder,
                                            "test_bwd",
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            &bwdTensors,
                                            &bwdNodes));

        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper bwdGraph(
            bwdBuilder.GetBufferPointer(), bwdBuilder.GetSize());
        const GpuResampleBwdPlanBuilder bwdPlanBuilder;
        ASSERT_TRUE(bwdPlanBuilder.isApplicable(bwdGraph.getNode(0), bwdGraph.getTensorMap()));
        const auto gpuBwdPlan = bwdPlanBuilder.buildNodePlan(bwdGraph, bwdGraph.getNode(0));

        Tensor<float> dyTensor(smallDims, smallStrides);
        Tensor<float> cpuDx(bigDims, bigStrides);
        Tensor<float> gpuDx(bigDims, bigStrides);
        fillWithRandomValues(dyTensor, -1.0f, 1.0f, RESAMPLE_TEST_SEED + 1);

        gpuBwdPlan->execute({{RESAMPLE_FIRST_UID, dyTensor.rawDeviceData()},
                             {RESAMPLE_SECOND_UID, gpuDx.rawDeviceData()},
                             {RESAMPLE_INDEX_UID, cpuIndex.rawDeviceData()}});
        gpuDx.markDeviceModified();

        const std::unordered_map<int64_t, void*> cpuBwdPack{
            {RESAMPLE_FIRST_UID, dyTensor.rawHostData()},
            {RESAMPLE_SECOND_UID, cpuDx.rawHostData()},
            {RESAMPLE_INDEX_UID, cpuIndex.rawHostData()}};
        cpuExecutor.execute(bwdBuilder.GetBufferPointer(), bwdBuilder.GetSize(), cpuBwdPack);
        cpuDx.markHostModified();

        EXPECT_TRUE(fpValidator.allClose(cpuDx, gpuDx));
    }
}
