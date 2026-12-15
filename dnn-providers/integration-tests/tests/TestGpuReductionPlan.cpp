// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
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

TEST(TestGpuReductionPlanBuilder, IsApplicableAcceptsAllNineModesAndDeclinesUnset)
{
    const GpuReductionPlanBuilder patient;
    const std::vector<ReductionMode> validModes = {ReductionMode::ADD,
                                                   ReductionMode::MUL,
                                                   ReductionMode::MIN_OP,
                                                   ReductionMode::MAX_OP,
                                                   ReductionMode::AMAX,
                                                   ReductionMode::AVG,
                                                   ReductionMode::NORM1,
                                                   ReductionMode::NORM2,
                                                   ReductionMode::MUL_NO_ZEROS};

    for(const auto mode : validModes)
    {
        const auto spec
            = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(mode, {2, 3, 4}, {2, 1, 4});
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << EnumNameReductionMode(mode);
    }

    const auto unsetSpec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
        ReductionMode::NOT_SET, {2, 3, 4}, {2, 1, 4});
    const auto unsetBuilder = hipdnn_test_sdk::utilities::createReductionGraph(unsetSpec);
    const auto unsetGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        unsetBuilder.GetBufferPointer(), unsetBuilder.GetSize());
    EXPECT_FALSE(patient.isApplicable(unsetGraph.getNode(0), unsetGraph.getTensorMap()));
}

TEST(TestGpuReductionPlanBuilder, IsApplicableDeclinesInvalidShapesAndRanks)
{
    const GpuReductionPlanBuilder patient;

    // Rank mismatch
    {
        const auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4}, {2, 3});
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Empty dims
    {
        const auto spec
            = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(ReductionMode::ADD, {}, {});
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Zero dim
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4}, {2, 1, 4});
        spec.x.dims = {0, 3, 4};
        spec.x.strides = {12, 4, 1};
        spec.y.dims = {0, 1, 4};
        spec.y.strides = {4, 4, 1};
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Output dim neither xDim nor 1
    {
        const auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 4, 4}, {2, 2, 4});
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // No reduced dim
    {
        const auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4}, {2, 3, 4});
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Missing strides
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4}, {2, 1, 4});
        spec.x.strides.reset();
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Mismatched strides rank
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3, 4}, {2, 1, 4});
        spec.y.strides = {4, 1};
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestGpuReductionPlanBuilder, IsApplicableDeclinesPassByValueOperands)
{
    const GpuReductionPlanBuilder patient;

    // Runtime PBV
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3}, {2, 1});
        spec.x.isRuntimePassByValue = true;
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // Baked PBV
    {
        auto spec = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
            ReductionMode::ADD, {2, 3}, {2, 1});
        spec.y.bakedValue = 1.0f;
        const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestGpuReductionPlanBuilder, IsApplicableAcceptsHighRank)
{
    const GpuReductionPlanBuilder patient;
    const auto spec6 = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
        ReductionMode::ADD, {2, 2, 3, 2, 2, 4}, {2, 1, 3, 1, 2, 1});
    const auto builder6 = hipdnn_test_sdk::utilities::createReductionGraph(spec6);
    const auto graph6 = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder6.GetBufferPointer(), builder6.GetSize());
    EXPECT_TRUE(patient.isApplicable(graph6.getNode(0), graph6.getTensorMap()));

    const auto spec9 = hipdnn_test_sdk::utilities::ReductionGraphSpec::packed(
        ReductionMode::MAX_OP, {2, 1, 2, 2, 3, 2, 2, 2, 2}, {2, 1, 1, 2, 1, 2, 2, 1, 2});
    const auto builder9 = hipdnn_test_sdk::utilities::createReductionGraph(spec9);
    const auto graph9 = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder9.GetBufferPointer(), builder9.GetSize());
    EXPECT_TRUE(patient.isApplicable(graph9.getNode(0), graph9.getTensorMap()));
}

TEST(TestGpuReductionPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::invalid_argument);
}

TEST(TestGpuReductionPlanDeviceFp32, ExecutePlanRankSix)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_test_sdk::utilities::ReductionGraphSpec;

    const std::vector<int64_t> xDims = {2, 3, 2, 4, 2, 3};
    const std::vector<int64_t> yDims = {2, 1, 2, 1, 2, 1};
    const auto spec = ReductionGraphSpec::packed(ReductionMode::ADD, xDims, yDims);
    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuReductionPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(xDims);
    hipdnn_data_sdk::utilities::Tensor<float> yGpu(yDims);
    hipdnn_data_sdk::utilities::Tensor<float> yCpu(yDims);

    hipdnn_test_sdk::utilities::fillWithRandomValues(
        xTensor, -1.0f, 1.0f, hipdnn_test_sdk::utilities::getGlobalTestSeed());

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[ReductionGraphSpec::X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[ReductionGraphSpec::Y_UID] = yGpu.rawDeviceData();
    gpuPlan->execute(gpuVariantPack);
    yGpu.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[ReductionGraphSpec::X_UID] = xTensor.rawHostData();
    cpuVariantPack[ReductionGraphSpec::Y_UID] = yCpu.rawHostData();
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    yCpu.markHostModified();

    const float* gpuHost = yGpu.memory().hostData();
    const float* cpuHost = yCpu.memory().hostData();
    for(size_t i = 0; i < yCpu.elementCount(); ++i)
    {
        EXPECT_NEAR(
            gpuHost[i], cpuHost[i], hipdnn_test_sdk::utilities::reduction::getTolerance<float>())
            << "Mismatch at index " << i;
    }
}
