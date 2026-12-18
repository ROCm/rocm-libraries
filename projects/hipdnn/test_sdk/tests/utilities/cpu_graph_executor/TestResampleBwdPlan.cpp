// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <gtest/gtest.h>

#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleBwd.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ResampleBwdPlan.hpp>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_test_sdk::utilities;

namespace
{

template <typename Type>
void fillSequential(Tensor<Type>& tensor)
{
    auto* data = tensor.memory().hostData();
    for(size_t i = 0; i < tensor.elementCount(); ++i)
    {
        data[i] = static_cast<Type>(i + 1);
    }
    tensor.memory().markHostModified();
}

// Maxpool indices with a 2x2 window on a 4x4 input of linear elements
void fillMaxpoolIndex(Tensor<int32_t>& index)
{
    index.memory().hostData()[0] = 5;
    index.memory().hostData()[1] = 7;
    index.memory().hostData()[2] = 13;
    index.memory().hostData()[3] = 15;
    index.memory().markHostModified();
}

// `source` with dy and dx (uids 1 and 2) of the given storage types and the node of the given
// compute type.
flatbuffers::FlatBufferBuilder withTypes(const flatbuffers::FlatBufferBuilder& source,
                                         DataType dyType,
                                         DataType dxType,
                                         DataType computeType)
{
    const std::unique_ptr<GraphT> graph(GetGraph(source.GetBufferPointer())->UnPack());
    for(const auto& tensor : graph->tensors)
    {
        if(tensor->uid == 1)
        {
            tensor->data_type = dyType;
        }
        else if(tensor->uid == 2)
        {
            tensor->data_type = dxType;
        }
    }
    for(const auto& node : graph->nodes)
    {
        node->compute_data_type = computeType;
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graph.get()));
    return builder;
}

// Runs the plan on tensors stored as StorageType with the node's compute type `computeType` and
// expects dx bit-identical to the reference called directly with ComputeType.
template <typename StorageType, typename ComputeType>
void expectPlanMatchesReference(DataType storageType, DataType computeType, ResampleMode mode)
{
    const bool withIndex = mode == ResampleMode::MAXPOOL;
    const auto builder = withTypes(
        createValidResampleBwdGraph(withIndex, mode), storageType, storageType, computeType);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& attributes = *graph.getNode(0).attributes_as_ResampleBwdAttributes();

    Tensor<StorageType> planDy({1, 1, 2, 2});
    Tensor<StorageType> planDx({1, 1, 4, 4});
    Tensor<int32_t> index({1, 1, 2, 2});
    Tensor<StorageType> directDy({1, 1, 2, 2});
    Tensor<StorageType> directDx({1, 1, 4, 4});
    fillSequential(planDy);
    fillSequential(directDy);
    fillMaxpoolIndex(index);

    const auto* indexAttributes
        = withIndex ? graph.getTensorMap().at(attributes.index_tensor_uid().value()) : nullptr;
    ResampleBwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.dy_tensor_uid()),
                             *graph.getTensorMap().at(attributes.dx_tensor_uid()),
                             indexAttributes,
                             computeType);
    ResampleBwdPlan plan(std::move(params));

    std::unordered_map<int64_t, void*> variantPack{{1, planDy.memory().hostData()},
                                                   {2, planDx.memory().hostData()}};
    if(withIndex)
    {
        variantPack[3] = index.memory().hostData();
    }
    plan.execute(variantPack);

    CpuFpReferenceResampleBwd::backward<StorageType, StorageType, ComputeType, int32_t>(
        directDy,
        directDx,
        {0, 0},
        {2, 2},
        {2, 2},
        mode,
        PaddingMode::ZERO_PAD,
        withIndex ? &index : nullptr);

    const CpuFpReferenceValidation<StorageType> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(directDx, planDx));
}

} // namespace

TEST(TestResampleBwdPlan, ExecuteMatchesCpuReference)
{
    const auto builder = createValidResampleBwdGraph(false, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attributes = *node.attributes_as_ResampleBwdAttributes();

    Tensor<float> planDy({1, 1, 2, 2});
    Tensor<float> planDx({1, 1, 4, 4});
    Tensor<float> directDy({1, 1, 2, 2});
    Tensor<float> directDx({1, 1, 4, 4});
    fillSequential(planDy);
    fillSequential(directDy);

    ResampleBwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.dy_tensor_uid()),
                             *graph.getTensorMap().at(attributes.dx_tensor_uid()));
    ResampleBwdPlan plan(std::move(params));

    const std::unordered_map<int64_t, void*> variantPack{{1, planDy.memory().hostData()},
                                                         {2, planDx.memory().hostData()}};
    plan.execute(variantPack);

    CpuFpReferenceResampleBwd::backward<float, float, float, int32_t>(
        directDy,
        directDx,
        {0, 0},
        {2, 2},
        {2, 2},
        ResampleMode::AVGPOOL_EXCLUDE_PADDING,
        PaddingMode::ZERO_PAD);

    const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(directDx, planDx));
}

TEST(TestResampleBwdPlan, ExecuteReadsIndexTensor)
{
    const auto builder = createValidResampleBwdGraph(true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attributes = *node.attributes_as_ResampleBwdAttributes();

    Tensor<float> dy({1, 1, 2, 2});
    Tensor<float> dx({1, 1, 4, 4});
    Tensor<int32_t> index({1, 1, 2, 2});
    fillSequential(dy);
    fillMaxpoolIndex(index);

    const auto* indexAttributes = graph.getTensorMap().at(attributes.index_tensor_uid().value());
    ResampleBwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.dy_tensor_uid()),
                             *graph.getTensorMap().at(attributes.dx_tensor_uid()),
                             indexAttributes);
    ResampleBwdPlan plan(std::move(params));

    const std::unordered_map<int64_t, void*> variantPack{
        {1, dy.memory().hostData()}, {2, dx.memory().hostData()}, {3, index.memory().hostData()}};
    plan.execute(variantPack);

    // Verify that the dx tensor has been populated correctly
    // since, for maxpool, the dx values should be equal to the
    // corresponding dy values at the indices specified in the
    // index tensor
    EXPECT_EQ(dx.memory().hostData()[5], dy.memory().hostData()[0]);
    EXPECT_EQ(dx.memory().hostData()[7], dy.memory().hostData()[1]);
    EXPECT_EQ(dx.memory().hostData()[13], dy.memory().hostData()[2]);
    EXPECT_EQ(dx.memory().hostData()[15], dy.memory().hostData()[3]);
}

// Narrow storage types are converted to the compute type at load and back at store; the result
// equals the reference called with those storage types and the same compute type.
TEST(TestResampleBwdPlan, ExecuteHalfStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ResampleMode::MAXPOOL);
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ResampleMode::AVGPOOL_INCLUDE_PADDING);
}

TEST(TestResampleBwdPlan, ExecuteBrainFloatStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, float>(
        DataType::BFLOAT16, DataType::FLOAT, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
}

// The plan follows the node's compute type; it does not fix one.
TEST(TestResampleBwdPlan, ExecuteFloatStorageWithDoubleCompute)
{
    expectPlanMatchesReference<float, double>(
        DataType::FLOAT, DataType::DOUBLE, ResampleMode::AVGPOOL_INCLUDE_PADDING);
}

TEST(TestResampleBwdPlan, ExecuteHalfComputeRoundsEveryOperation)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::half>(
        DataType::HALF, DataType::HALF, ResampleMode::AVGPOOL_INCLUDE_PADDING);
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, hipdnn_data_sdk::types::bfloat16>(
        DataType::BFLOAT16, DataType::BFLOAT16, ResampleMode::MAXPOOL);
}

TEST(TestResampleBwdPlanBuilder, PlanConstruction)
{
    const auto builder = createValidResampleBwdGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    const ResampleBwdPlanBuilder planBuilder;

    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    EXPECT_NE(dynamic_cast<ResampleBwdPlan*>(builtPlan.get()), nullptr);
}

// The builder asks the shared rule; the rule's own contract is tested with the rule.
TEST(TestResampleBwdPlanBuilder, IsApplicableFollowsTheRule)
{
    const ResampleBwdPlanBuilder planBuilder;

    const auto source = createValidResampleBwdGraph();
    for(const auto& [dy, dx, compute] :
        {std::make_tuple(DataType::HALF, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT),
         std::make_tuple(DataType::FP8_E4M3, DataType::HALF, DataType::HALF)})
    {
        const auto builder = withTypes(source, dy, dx, compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << dy << " " << dx << " " << compute;
    }

    for(const auto& [dy, dx, compute] :
        {std::make_tuple(DataType::INT8, DataType::INT8, DataType::FLOAT),
         std::make_tuple(DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::INT32)})
    {
        const auto builder = withTypes(source, dy, dx, compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << dy << " " << dx << " " << compute;
    }
}

TEST(TestResampleBwdGraphBuilder, PreservesIndexTensorPresence)
{
    const auto noIndexBuilder = createValidResampleBwdGraph(false);
    const GraphWrapper noIndexGraph(noIndexBuilder.GetBufferPointer(), noIndexBuilder.GetSize());
    const auto& noIndexAttr = *noIndexGraph.getNode(0).attributes_as_ResampleBwdAttributes();
    EXPECT_FALSE(noIndexAttr.index_tensor_uid().has_value());

    const auto indexBuilder = createValidResampleBwdGraph(true);
    const GraphWrapper indexGraph(indexBuilder.GetBufferPointer(), indexBuilder.GetSize());
    const auto& indexAttr = *indexGraph.getNode(0).attributes_as_ResampleBwdAttributes();
    ASSERT_TRUE(indexAttr.index_tensor_uid().has_value());
    EXPECT_EQ(indexAttr.index_tensor_uid().value(), 3);
}

TEST(TestResampleBwdPlanBuilder, IsApplicableIndexTensorPresence)
{
    const ResampleBwdPlanBuilder planBuilder;

    const auto builder = createValidResampleBwdGraph(false, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Max pooling needs the index tensor the forward pass wrote
    const auto maxpoolNoIndex = createValidResampleBwdGraph(false, ResampleMode::MAXPOOL);
    const GraphWrapper maxpoolNoIndexGraph(maxpoolNoIndex.GetBufferPointer(),
                                           maxpoolNoIndex.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(maxpoolNoIndexGraph.getNode(0),
                                          maxpoolNoIndexGraph.getTensorMap()));

    const auto indexBuilderFbb = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
    const GraphWrapper indexGraph(indexBuilderFbb.GetBufferPointer(), indexBuilderFbb.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(indexGraph.getNode(0), indexGraph.getTensorMap()));

    // The index tensor the node names must be in the graph
    auto indexMapCopy = indexGraph.getTensorMap();
    indexMapCopy.erase(3);
    EXPECT_FALSE(planBuilder.isApplicable(indexGraph.getNode(0), indexMapCopy));

    auto tensorMapCopy = graph.getTensorMap();
    tensorMapCopy.erase(1);
    EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestResampleBwdPlanBuilder, RejectsUnsupportedResampleModes)
{
    const ResampleBwdPlanBuilder planBuilder;

    for(const auto mode : {ResampleMode::NOT_SET, static_cast<ResampleMode>(127)})
    {
        const auto builder = createValidResampleBwdGraph(true, mode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleBwdPlanBuilder, BuildNodePlan)
{
    const auto builder = createValidResampleBwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const ResampleBwdPlanBuilder planBuilder;
    EXPECT_NO_THROW(planBuilder.buildNodePlan(graph, graph.getNode(0)));

    const auto reductionBuilder = createReductionGraph();
    const GraphWrapper reductionGraph(reductionBuilder.GetBufferPointer(),
                                      reductionBuilder.GetSize());
    EXPECT_THROW(planBuilder.buildNodePlan(reductionGraph, reductionGraph.getNode(0)),
                 std::runtime_error);
}

TEST(TestResampleBwdPlanBuilder, RejectsAvgPoolWithIndexTensor)
{
    const ResampleBwdPlanBuilder planBuilder;

    for(const auto mode :
        {ResampleMode::AVGPOOL_EXCLUDE_PADDING, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        const auto builder = createValidResampleBwdGraph(true, mode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleBwdPlanBuilder, RejectsInvalidGeometryAndAttributes)
{
    const ResampleBwdPlanBuilder planBuilder;

    const auto checkDeclined = [&](auto&& mutator) {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        mutator(*graphT);
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    };

    // Invalid post_padding (>= window, negative, wrong length)
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->post_padding = {2, 0}; });
    checkDeclined([](GraphT& g) {
        g.nodes[0]->attributes.AsResampleBwdAttributes()->post_padding = {-1, 0};
    });
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->post_padding = {0}; });

    // Invalid pre_padding
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->pre_padding = {2, 0}; });
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->pre_padding = {-1, 0}; });

    // Non-positive stride / window
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->stride = {0, 2}; });
    checkDeclined(
        [](GraphT& g) { g.nodes[0]->attributes.AsResampleBwdAttributes()->window = {0, 2}; });

    // dy / dx / index shape mismatch
    checkDeclined([](GraphT& g) { g.tensors[0]->dims = {1, 1, 3, 2}; });
    checkDeclined([](GraphT& g) { g.tensors[1]->dims = {1, 1, 6, 4}; });
    checkDeclined([](GraphT& g) { g.tensors[2]->dims = {1, 1, 3, 2}; });

    // Batch / channel mismatch
    checkDeclined([](GraphT& g) { g.tensors[0]->dims = {2, 1, 2, 2}; });
    checkDeclined([](GraphT& g) { g.tensors[0]->dims = {1, 3, 2, 2}; });

    // Rank 2D and 6D rejected
    checkDeclined([](GraphT& g) {
        for(auto& t : g.tensors)
        {
            t->dims = {1, 1};
            t->strides = {1, 1};
        }
        auto* attrs = g.nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding.clear();
        attrs->post_padding.clear();
        attrs->stride.clear();
        attrs->window.clear();
    });
    checkDeclined([](GraphT& g) {
        g.tensors[0]->dims = {1, 1, 2, 2, 2, 2};
        g.tensors[0]->strides = {16, 16, 8, 4, 2, 1};
        g.tensors[1]->dims = {1, 1, 4, 4, 4, 4};
        g.tensors[1]->strides = {256, 256, 64, 16, 4, 1};
        g.tensors[2]->dims = {1, 1, 2, 2, 2, 2};
        g.tensors[2]->strides = {16, 16, 8, 4, 2, 1};
        auto* attrs = g.nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding = {0, 0, 0, 0};
        attrs->post_padding = {0, 0, 0, 0};
        attrs->stride = {2, 2, 2, 2};
        attrs->window = {2, 2, 2, 2};
    });

    // Strides rank mismatch
    checkDeclined([](GraphT& g) { g.tensors[0]->strides = {4, 2, 1}; });
    checkDeclined([](GraphT& g) { g.tensors[2]->strides = {4, 2, 1}; });
}

TEST(TestResampleBwdPlanBuilder, RejectsRaggedAndPassByValueTensors)
{
    const ResampleBwdPlanBuilder planBuilder;

    {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[0]->ragged_offset_tensor_uid = 99;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    for(const size_t idx : {0U, 1U, 2U})
    {
        const auto source = createValidResampleBwdGraph(true, ResampleMode::MAXPOOL);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[idx]->is_runtime_pass_by_value = true;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleBwdPlanBuilder, EnforcesSpatialElementLimitForMaxPoolingWithIndex)
{
    const ResampleBwdPlanBuilder planBuilder;

    const auto check = [&](const std::vector<int64_t>& dxDims,
                           const std::vector<int64_t>& window,
                           const std::vector<int64_t>& dyDims,
                           ResampleMode mode,
                           bool withIndex,
                           bool expectedApplicable) {
        const auto source = createValidResampleBwdGraph(withIndex, mode);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = dyDims;
        graphT->tensors[0]->strides = hipdnn_data_sdk::utilities::generateStrides(dyDims);
        graphT->tensors[1]->dims = dxDims;
        graphT->tensors[1]->strides = hipdnn_data_sdk::utilities::generateStrides(dxDims);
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
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()),
                  expectedApplicable);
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

TEST(TestResampleBwdPlan, ExecuteOneDimensionalSpatialWithAsymmetricPadding)
{
    const ResampleBwdPlanBuilder planBuilder;

    for(const auto mode : {ResampleMode::MAXPOOL, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        const bool withIndex = (mode == ResampleMode::MAXPOOL);
        const auto source = createValidResampleBwdGraph(withIndex, mode);
        const std::unique_ptr<GraphT> graphT(GetGraph(source.GetBufferPointer())->UnPack());
        graphT->tensors[0]->dims = {1, 2, 2};
        graphT->tensors[0]->strides = {4, 2, 1};
        graphT->tensors[1]->dims = {1, 2, 5};
        graphT->tensors[1]->strides = {10, 5, 1};
        if(withIndex)
        {
            graphT->tensors[2]->dims = {1, 2, 2};
            graphT->tensors[2]->strides = {4, 2, 1};
        }
        auto* attrs = graphT->nodes[0]->attributes.AsResampleBwdAttributes();
        attrs->pre_padding = {0};
        attrs->post_padding = {1};
        attrs->stride = {2};
        attrs->window = {3};

        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

        const auto plan = planBuilder.buildNodePlan(graph, graph.getNode(0));

        Tensor<float> planDy({1, 2, 2});
        Tensor<float> planDx({1, 2, 5});
        Tensor<int32_t> index({1, 2, 2});
        Tensor<float> directDy({1, 2, 2});
        Tensor<float> directDx({1, 2, 5});
        fillSequential(planDy);
        fillSequential(directDy);
        index.memory().hostData()[0] = 1;
        index.memory().hostData()[1] = 4;
        index.memory().hostData()[2] = 0;
        index.memory().hostData()[3] = 3;
        index.memory().markHostModified();

        std::unordered_map<int64_t, void*> variantPack{{1, planDy.memory().hostData()},
                                                       {2, planDx.memory().hostData()}};
        if(withIndex)
        {
            variantPack[3] = index.memory().hostData();
        }
        plan->execute(variantPack);

        CpuFpReferenceResampleBwd::backward<float, float, float, int32_t>(directDy,
                                                                          directDx,
                                                                          {0},
                                                                          {1},
                                                                          {2},
                                                                          {3},
                                                                          mode,
                                                                          PaddingMode::ZERO_PAD,
                                                                          withIndex ? &index
                                                                                    : nullptr);

        const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);
        EXPECT_TRUE(validator.allClose(directDx, planDx));
    }
}
