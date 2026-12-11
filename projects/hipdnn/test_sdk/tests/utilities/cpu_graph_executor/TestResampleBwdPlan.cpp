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
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ResampleFwdPlan.hpp>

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
    const auto builder = createValidResampleBwdGraph(true, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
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

namespace
{

// A max-pool backward graph whose window covers the whole h x w input: dy and the index hold one
// value, dx is h x w. Stride 1, no padding.
flatbuffers::FlatBufferBuilder wholeImageBwdGraph(int64_t h, int64_t w, DataType indexType)
{
    const auto source = createValidResampleBwdGraph(true);
    const std::unique_ptr<GraphT> graph(GetGraph(source.GetBufferPointer())->UnPack());
    for(const auto& tensor : graph->tensors)
    {
        const bool isDx = tensor->uid == 2;
        tensor->dims = isDx ? std::vector<int64_t>{1, 1, h, w} : std::vector<int64_t>{1, 1, 1, 1};
        tensor->strides
            = isDx ? std::vector<int64_t>{h * w, h * w, w, 1} : std::vector<int64_t>{1, 1, 1, 1};
        if(tensor->uid == 3)
        {
            tensor->data_type = indexType;
        }
    }
    auto* attributes = graph->nodes.at(0)->attributes.AsResampleBwdAttributes();
    attributes->window = {h, w};
    attributes->stride = {1, 1};
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graph.get()));
    return builder;
}

} // namespace

// MIOpen's 1-byte index is unsigned and travels as DataType::INT8. A position above 127 must
// survive forward then backward: read as int8_t it would turn negative and route no gradient.
TEST(TestResampleIndexRoundTrip, Int8IndexAbove127RoutesTheGradientToTheMaxPosition)
{
    constexpr int64_t H = 15;
    constexpr int64_t W = 17; // 255 positions: the most a byte index holds
    constexpr int64_t MAX_POSITION = 200;

    const auto fwdBuilder
        = createResampleFwdGraph(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                              {1, 1, H, W},
                                                              {H, W},
                                                              {1, 1},
                                                              {0, 0},
                                                              DataType::FLOAT,
                                                              DataType::INT8));
    const GraphWrapper fwdGraph(fwdBuilder.GetBufferPointer(), fwdBuilder.GetSize());
    const ResampleFwdPlanBuilder fwdPlanBuilder;
    ASSERT_TRUE(fwdPlanBuilder.isApplicable(fwdGraph.getNode(0), fwdGraph.getTensorMap()));
    const auto fwdPlan = fwdPlanBuilder.buildNodePlan(fwdGraph, fwdGraph.getNode(0));

    Tensor<float> x({1, 1, H, W});
    Tensor<float> y({1, 1, 1, 1});
    Tensor<uint8_t> index({1, 1, 1, 1});
    for(size_t i = 0; i < x.elementCount(); ++i)
    {
        x.memory().hostData()[i] = 0.0f;
    }
    x.memory().hostData()[MAX_POSITION] = 1.0f;
    x.memory().markHostModified();

    fwdPlan->execute({{ResampleFwdGraphSpec::X_UID, x.memory().hostData()},
                      {ResampleFwdGraphSpec::Y_UID, y.memory().hostData()},
                      {ResampleFwdGraphSpec::INDEX_UID, index.memory().hostData()}});
    EXPECT_EQ(index.memory().hostData()[0], MAX_POSITION);

    const auto bwdBuilder = wholeImageBwdGraph(H, W, DataType::INT8);
    const GraphWrapper bwdGraph(bwdBuilder.GetBufferPointer(), bwdBuilder.GetSize());
    const ResampleBwdPlanBuilder bwdPlanBuilder;
    ASSERT_TRUE(bwdPlanBuilder.isApplicable(bwdGraph.getNode(0), bwdGraph.getTensorMap()));
    const auto bwdPlan = bwdPlanBuilder.buildNodePlan(bwdGraph, bwdGraph.getNode(0));

    Tensor<float> dy({1, 1, 1, 1});
    Tensor<float> dx({1, 1, H, W});
    dy.memory().hostData()[0] = 5.0f;
    dy.memory().markHostModified();

    bwdPlan->execute(
        {{1, dy.memory().hostData()}, {2, dx.memory().hostData()}, {3, index.memory().hostData()}});

    for(int64_t i = 0; i < H * W; ++i)
    {
        EXPECT_EQ(dx.memory().hostData()[i], i == MAX_POSITION ? 5.0f : 0.0f) << "position " << i;
    }
}
