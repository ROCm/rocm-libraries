// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <memory>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleFwd.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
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

// `source` with x and y (uids 1 and 2) of the given storage types and the node of the given
// compute type.
flatbuffers::FlatBufferBuilder withTypes(const flatbuffers::FlatBufferBuilder& source,
                                         DataType xType,
                                         DataType yType,
                                         DataType computeType)
{
    const std::unique_ptr<GraphT> graph(GetGraph(source.GetBufferPointer())->UnPack());
    for(const auto& tensor : graph->tensors)
    {
        if(tensor->uid == 1)
        {
            tensor->data_type = xType;
        }
        else if(tensor->uid == 2)
        {
            tensor->data_type = yType;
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
// expects y and the index bit-identical to the reference called directly with ComputeType.
template <typename StorageType, typename ComputeType>
void expectPlanMatchesReference(DataType storageType,
                                DataType computeType,
                                ResampleMode mode,
                                bool withIndex)
{
    const auto builder = withTypes(
        createValidResampleFwdGraph(withIndex ? std::optional<bool>(true) : std::nullopt, mode),
        storageType,
        storageType,
        computeType);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& attributes = *graph.getNode(0).attributes_as_ResampleFwdAttributes();

    Tensor<StorageType> planX({1, 1, 4, 4});
    Tensor<StorageType> planY({1, 1, 2, 2});
    Tensor<int32_t> planIndex({1, 1, 2, 2});
    Tensor<StorageType> directX({1, 1, 4, 4});
    Tensor<StorageType> directY({1, 1, 2, 2});
    Tensor<int32_t> directIndex({1, 1, 2, 2});
    fillSequential(planX);
    fillSequential(directX);

    const auto* indexAttributes
        = withIndex ? graph.getTensorMap().at(attributes.index_tensor_uid().value()) : nullptr;
    ResampleFwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.x_tensor_uid()),
                             *graph.getTensorMap().at(attributes.y_tensor_uid()),
                             indexAttributes,
                             computeType);
    ResampleFwdPlan plan(std::move(params));

    std::unordered_map<int64_t, void*> variantPack{{1, planX.memory().hostData()},
                                                   {2, planY.memory().hostData()}};
    if(withIndex)
    {
        variantPack[3] = planIndex.memory().hostData();
    }
    plan.execute(variantPack);

    CpuFpReferenceResampleFwd::forward<StorageType, StorageType, ComputeType, int32_t>(
        directX,
        directY,
        {0, 0},
        {2, 2},
        {2, 2},
        mode,
        PaddingMode::ZERO_PAD,
        withIndex ? &directIndex : nullptr);

    const CpuFpReferenceValidation<StorageType> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(directY, planY));
    if(withIndex)
    {
        for(size_t i = 0; i < planIndex.elementCount(); ++i)
        {
            EXPECT_EQ(planIndex.memory().hostData()[i], directIndex.memory().hostData()[i]);
        }
    }
}

} // namespace

TEST(TestResampleFwdPlan, ExecuteMatchesCpuReference)
{
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attributes = *node.attributes_as_ResampleFwdAttributes();

    Tensor<float> planX({1, 1, 4, 4});
    Tensor<float> planY({1, 1, 2, 2});
    Tensor<float> directX({1, 1, 4, 4});
    Tensor<float> directY({1, 1, 2, 2});
    fillSequential(planX);
    fillSequential(directX);

    ResampleFwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.x_tensor_uid()),
                             *graph.getTensorMap().at(attributes.y_tensor_uid()));
    ResampleFwdPlan plan(std::move(params));

    const std::unordered_map<int64_t, void*> variantPack{{1, planX.memory().hostData()},
                                                         {2, planY.memory().hostData()}};
    plan.execute(variantPack);

    CpuFpReferenceResampleFwd::forward<float, float, float>(
        directX, directY, {0, 0}, {2, 2}, {2, 2}, ResampleMode::MAXPOOL, PaddingMode::ZERO_PAD);

    const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);
    EXPECT_TRUE(validator.allClose(directY, planY));
}

TEST(TestResampleFwdPlan, ExecuteWritesGeneratedIndex)
{
    const auto builder = createValidResampleFwdGraph(true);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attributes = *node.attributes_as_ResampleFwdAttributes();

    Tensor<float> x({1, 1, 4, 4});
    Tensor<float> y({1, 1, 2, 2});
    Tensor<int32_t> index({1, 1, 2, 2});
    fillSequential(x);

    const auto* indexAttributes = graph.getTensorMap().at(attributes.index_tensor_uid().value());
    ResampleFwdParams params(attributes,
                             *graph.getTensorMap().at(attributes.x_tensor_uid()),
                             *graph.getTensorMap().at(attributes.y_tensor_uid()),
                             indexAttributes);
    ResampleFwdPlan plan(std::move(params));

    const std::unordered_map<int64_t, void*> variantPack{
        {1, x.memory().hostData()}, {2, y.memory().hostData()}, {3, index.memory().hostData()}};
    plan.execute(variantPack);

    EXPECT_EQ(index.memory().hostData()[0], 5);
    EXPECT_EQ(index.memory().hostData()[1], 7);
    EXPECT_EQ(index.memory().hostData()[2], 13);
    EXPECT_EQ(index.memory().hostData()[3], 15);
}

// Narrow storage types are converted to the compute type at load and back at store; the result
// equals the reference called with those storage types and the same compute type.
TEST(TestResampleFwdPlan, ExecuteHalfStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ResampleMode::MAXPOOL, true);
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ResampleMode::AVGPOOL_INCLUDE_PADDING, false);
}

TEST(TestResampleFwdPlan, ExecuteBrainFloatStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, float>(
        DataType::BFLOAT16, DataType::FLOAT, ResampleMode::AVGPOOL_EXCLUDE_PADDING, false);
}

// The plan follows the node's compute type; it does not fix one.
TEST(TestResampleFwdPlan, ExecuteFloatStorageWithDoubleCompute)
{
    expectPlanMatchesReference<float, double>(
        DataType::FLOAT, DataType::DOUBLE, ResampleMode::AVGPOOL_INCLUDE_PADDING, false);
}

TEST(TestResampleFwdPlan, ExecuteHalfComputeRoundsEveryOperation)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::half>(
        DataType::HALF, DataType::HALF, ResampleMode::AVGPOOL_INCLUDE_PADDING, false);
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, hipdnn_data_sdk::types::bfloat16>(
        DataType::BFLOAT16, DataType::BFLOAT16, ResampleMode::MAXPOOL, true);
}

TEST(TestResampleFwdGraphBuilder, PreservesOptionalGenerateIndex)
{
    const auto absentBuilder = createValidResampleFwdGraph();
    const GraphWrapper absentGraph(absentBuilder.GetBufferPointer(), absentBuilder.GetSize());
    const auto& absentAttributes = *absentGraph.getNode(0).attributes_as_ResampleFwdAttributes();
    EXPECT_FALSE(absentAttributes.generate_index().has_value());

    const auto falseBuilder = createValidResampleFwdGraph(false);
    const GraphWrapper falseGraph(falseBuilder.GetBufferPointer(), falseBuilder.GetSize());
    const auto& falseAttributes = *falseGraph.getNode(0).attributes_as_ResampleFwdAttributes();
    ASSERT_TRUE(falseAttributes.generate_index().has_value());
    EXPECT_FALSE(falseAttributes.generate_index().value());

    const auto trueBuilder = createValidResampleFwdGraph(true);
    const GraphWrapper trueGraph(trueBuilder.GetBufferPointer(), trueBuilder.GetSize());
    const auto& trueAttributes = *trueGraph.getNode(0).attributes_as_ResampleFwdAttributes();
    ASSERT_TRUE(trueAttributes.generate_index().has_value());
    EXPECT_TRUE(trueAttributes.generate_index().value());
}

TEST(TestResampleFwdPlanBuilder, IsApplicable)
{
    const ResampleFwdPlanBuilder planBuilder;

    // With and without an index tensor
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    const auto indexBuilderFbb = createValidResampleFwdGraph(true);
    const GraphWrapper indexGraph(indexBuilderFbb.GetBufferPointer(), indexBuilderFbb.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(indexGraph.getNode(0), indexGraph.getTensorMap()));

    auto tensorMapCopy = graph.getTensorMap();
    tensorMapCopy.erase(1);
    EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), tensorMapCopy));

    // The index tensor the node names must be in the graph
    auto indexMapCopy = indexGraph.getTensorMap();
    indexMapCopy.erase(3);
    EXPECT_FALSE(planBuilder.isApplicable(indexGraph.getNode(0), indexMapCopy));
}

// The builder asks the shared rule; the rule's own contract is tested with the rule.
TEST(TestResampleFwdPlanBuilder, IsApplicableFollowsTheRule)
{
    const ResampleFwdPlanBuilder planBuilder;

    const auto source = createValidResampleFwdGraph(true);
    for(const auto& [x, y, compute] :
        {std::make_tuple(DataType::HALF, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT),
         std::make_tuple(DataType::FP8_E4M3, DataType::HALF, DataType::HALF)})
    {
        const auto builder = withTypes(source, x, y, compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << x << " " << y << " " << compute;
    }

    for(const auto& [x, y, compute] :
        {std::make_tuple(DataType::INT8, DataType::INT8, DataType::FLOAT),
         std::make_tuple(DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::INT32)})
    {
        const auto builder = withTypes(source, x, y, compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << x << " " << y << " " << compute;
    }
}

TEST(TestResampleFwdPlanBuilder, RejectsUnsupportedModes)
{
    const ResampleFwdPlanBuilder planBuilder;

    for(const auto mode : {ResampleMode::NOT_SET, static_cast<ResampleMode>(127)})
    {
        const auto builder = createValidResampleFwdGraph(std::nullopt, mode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleFwdPlanBuilder, RejectsUnsupportedPaddingModes)
{
    const ResampleFwdPlanBuilder planBuilder;

    for(const auto paddingMode : {PaddingMode::PADDING_NOT_SET, static_cast<PaddingMode>(127)})
    {
        const auto builder
            = createValidResampleFwdGraph(std::nullopt, ResampleMode::MAXPOOL, paddingMode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleFwdPlanBuilder, PlanConstruction)
{
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const ResampleFwdPlanBuilder planBuilder;
    const auto builtPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));
    EXPECT_NE(dynamic_cast<ResampleFwdPlan*>(builtPlan.get()), nullptr);
}

TEST(TestResampleFwdPlanBuilder, BuildNodePlan)
{
    const auto builder = createValidResampleFwdGraph();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const ResampleFwdPlanBuilder planBuilder;
    EXPECT_NO_THROW(planBuilder.buildNodePlan(graph, graph.getNode(0)));

    const auto reductionBuilder = createReductionGraph();
    const GraphWrapper reductionGraph(reductionBuilder.GetBufferPointer(),
                                      reductionBuilder.GetSize());
    EXPECT_THROW(planBuilder.buildNodePlan(reductionGraph, reductionGraph.getNode(0)),
                 std::runtime_error);
}

TEST(TestResampleFwdPlanBuilder, RejectsAvgPoolWithIndexTensor)
{
    const ResampleFwdPlanBuilder planBuilder;

    for(const auto mode :
        {ResampleMode::AVGPOOL_EXCLUDE_PADDING, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        const auto builder = createValidResampleFwdGraph(true, mode);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleFwdPlanBuilder, ValidatesGenerateIndexConsistency)
{
    const ResampleFwdPlanBuilder planBuilder;

    // generate_index = true with index present -> accepted for MAXPOOL, declined for AVGPOOL
    {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        spec.generateIndex = true;
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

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
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // generate_index = true without index -> declined for MAXPOOL and AVGPOOL
    for(const auto mode : {ResampleMode::MAXPOOL, ResampleMode::AVGPOOL_EXCLUDE_PADDING})
    {
        auto spec = ResampleFwdGraphSpec::packed(
            mode, {1, 2, 4, 4}, {2, 2}, {2, 2}, {0, 0}, DataType::FLOAT);
        spec.generateIndex = true;
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // generate_index = std::nullopt with index present -> accepted for MAXPOOL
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
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    // generate_index = false without index -> accepted for MAXPOOL and AVGPOOL
    for(const auto mode : {ResampleMode::MAXPOOL, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        auto spec = ResampleFwdGraphSpec::packed(
            mode, {1, 2, 4, 4}, {2, 2}, {2, 2}, {0, 0}, DataType::FLOAT);
        spec.generateIndex = false;
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleFwdPlanBuilder, RejectsInvalidGeometryAndAttributes)
{
    const ResampleFwdPlanBuilder planBuilder;

    const auto checkDeclined = [&](auto&& mutator) {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        mutator(spec);
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    };

    // Invalid post_padding (>= window, negative, wrong length)
    checkDeclined([](ResampleFwdGraphSpec& s) { s.postPadding = {2, 0}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.postPadding = {-1, 0}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.postPadding = {0}; });

    // Invalid pre_padding
    checkDeclined([](ResampleFwdGraphSpec& s) { s.prePadding = {2, 0}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.prePadding = {-1, 0}; });

    // Non-positive stride / window
    checkDeclined([](ResampleFwdGraphSpec& s) { s.stride = {0, 2}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.window = {0, 2}; });

    // Output yDims mismatch
    checkDeclined([](ResampleFwdGraphSpec& s) { s.y.dims = {1, 2, 3, 2}; });

    // Index dims mismatch
    checkDeclined([](ResampleFwdGraphSpec& s) { s.index->dims = {1, 2, 3, 2}; });

    // Batch / channel mismatch
    checkDeclined([](ResampleFwdGraphSpec& s) { s.y.dims = {2, 2, 2, 2}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.y.dims = {1, 3, 2, 2}; });

    // Rank 2D and 6D rejected
    checkDeclined([](ResampleFwdGraphSpec& s) {
        s.x.dims = {1, 2};
        s.x.strides = {2, 1};
        s.y.dims = {1, 2};
        s.y.strides = {2, 1};
        s.index->dims = {1, 2};
        s.index->strides = {2, 1};
        s.prePadding = {};
        s.postPadding = {};
        s.stride = {};
        s.window = {};
    });
    checkDeclined([](ResampleFwdGraphSpec& s) {
        s = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                         {1, 2, 4, 4, 4, 4},
                                         {2, 2, 2, 2},
                                         {2, 2, 2, 2},
                                         {0, 0, 0, 0},
                                         DataType::FLOAT,
                                         DataType::INT32);
    });

    // Strides rank mismatch
    checkDeclined([](ResampleFwdGraphSpec& s) { s.x.strides = {16, 4, 1}; });
    checkDeclined([](ResampleFwdGraphSpec& s) { s.index->strides = {4, 2, 1}; });
}

TEST(TestResampleFwdPlanBuilder, RejectsRaggedAndPassByValueTensors)
{
    const ResampleFwdPlanBuilder planBuilder;

    {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        spec.x.raggedOffsetTensorUid = 99;
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }

    for(const int operand : {0, 1, 2})
    {
        auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                 {1, 2, 4, 4},
                                                 {2, 2},
                                                 {2, 2},
                                                 {0, 0},
                                                 DataType::FLOAT,
                                                 DataType::INT32);
        if(operand == 0)
        {
            spec.x.isRuntimePassByValue = true;
        }
        else if(operand == 1)
        {
            spec.y.isRuntimePassByValue = true;
        }
        else
        {
            spec.index->isRuntimePassByValue = true;
        }
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    }
}

TEST(TestResampleFwdPlanBuilder, EnforcesSpatialElementLimitForMaxPoolingWithIndex)
{
    const ResampleFwdPlanBuilder planBuilder;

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
        spec.y.strides = hipdnn_data_sdk::utilities::generateStrides(yDims);
        if(withIndex)
        {
            spec.index->dims = yDims;
            spec.index->strides = spec.y.strides;
        }
        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_EQ(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()),
                  expectedApplicable);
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

TEST(TestResampleFwdPlan, ExecuteOneDimensionalSpatialWithAsymmetricPadding)
{
    const ResampleFwdPlanBuilder planBuilder;

    for(const auto mode : {ResampleMode::MAXPOOL, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        const bool withIndex = (mode == ResampleMode::MAXPOOL);
        auto spec = ResampleFwdGraphSpec::packed(
            mode,
            {1, 2, 5},
            {3},
            {2},
            {0},
            DataType::FLOAT,
            withIndex ? std::optional<DataType>(DataType::INT32) : std::nullopt);
        spec.postPadding = {1};
        // (5 + 0 + 1 - 3) / 2 + 1 = 2
        spec.y.dims = {1, 2, 2};
        spec.y.strides = {4, 2, 1};
        if(withIndex)
        {
            spec.index->dims = {1, 2, 2};
            spec.index->strides = {4, 2, 1};
        }

        const auto builder = createResampleFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

        const auto plan = planBuilder.buildNodePlan(graph, graph.getNode(0));

        Tensor<float> planX({1, 2, 5});
        Tensor<float> planY({1, 2, 2});
        Tensor<int32_t> planIndex({1, 2, 2});
        Tensor<float> directX({1, 2, 5});
        Tensor<float> directY({1, 2, 2});
        Tensor<int32_t> directIndex({1, 2, 2});
        fillSequential(planX);
        fillSequential(directX);

        std::unordered_map<int64_t, void*> variantPack{{1, planX.memory().hostData()},
                                                       {2, planY.memory().hostData()}};
        if(withIndex)
        {
            variantPack[3] = planIndex.memory().hostData();
        }
        plan->execute(variantPack);

        CpuFpReferenceResampleFwd::forward<float, float, float, int32_t>(directX,
                                                                         directY,
                                                                         {0},
                                                                         {1},
                                                                         {2},
                                                                         {3},
                                                                         mode,
                                                                         spec.paddingMode,
                                                                         withIndex ? &directIndex
                                                                                   : nullptr);

        const CpuFpReferenceValidation<float> validator(0.0f, 0.0f);
        EXPECT_TRUE(validator.allClose(directY, planY));
        if(withIndex)
        {
            for(size_t i = 0; i < planIndex.elementCount(); ++i)
            {
                EXPECT_EQ(planIndex.memory().hostData()[i], directIndex.memory().hostData()[i]);
            }
        }
    }
}
