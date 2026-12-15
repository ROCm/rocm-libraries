// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include "RaggedGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuReductionPlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;

TEST(TestGpuReductionPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuReductionPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuReductionPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_ReductionAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->in_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuReductionPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph();

    const GpuReductionPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged
        = hipdnn_integration_tests::test_utils::markFirstTensorRagged(builder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuReductionPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

// The builder asks the shared rule; the rule's own contract is tested with the rule, and
// TestGpuReductionDataTypeParity checks that both executors follow it.
TEST(TestGpuReductionPlanBuilder, IsApplicableFollowsTheRule)
{
    const GpuReductionPlanBuilder patient;

    struct Types
    {
        DataType x;
        DataType y;
        DataType compute;
    };

    const std::vector<Types> accepted
        = {{DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT},
           {DataType::HALF, DataType::FLOAT, DataType::DOUBLE},
           {DataType::FP8_E4M3, DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16}};
    for(const auto& types : accepted)
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4, 5}, {2, 3, 1, 1}, types.x);
        spec.yDataType = types.y;
        spec.computeDataType = types.compute;
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << types.x << " " << types.y << " " << types.compute;
    }

    const std::vector<Types> declined = {{DataType::FLOAT, DataType::INT32, DataType::FLOAT},
                                         {DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT},
                                         {DataType::FLOAT, DataType::FLOAT, DataType::INT32},
                                         {DataType::FLOAT, DataType::FLOAT, DataType::UNSET}};
    for(const auto& types : declined)
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4, 5}, {2, 3, 1, 1}, types.x);
        spec.yDataType = types.y;
        spec.computeDataType = types.compute;
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << types.x << " " << types.y << " " << types.compute;
    }
}

TEST(TestGpuReductionPlanBuilder, IsApplicableReturnsFalseForIncorrectReductionMode)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto builder = hipdnn_test_sdk::utilities::createReductionGraph();
    auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuReductionPlanBuilder patient;

    auto nodeAttributes
        = const_cast<ReductionAttributes*>(graph.getNode(0).attributes_as_ReductionAttributes());
    ASSERT_NE(nodeAttributes, nullptr);
    ASSERT_TRUE(nodeAttributes->mutate_mode(static_cast<ReductionMode>(99))); // Invalid mode

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuReductionPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::invalid_argument);
}
