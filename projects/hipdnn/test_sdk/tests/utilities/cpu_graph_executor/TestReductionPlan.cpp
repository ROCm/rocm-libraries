// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "PointwiseGraphUtils.hpp"
#include "ReductionGraphUtils.hpp"
#include "ReductionTensorBundles.hpp"
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceReduction.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ReductionPlan.hpp>

using namespace hipdnn_sdk_test_utils;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;

namespace
{

template <typename StorageType>
void initTensorValues(TensorAttributesT& tensorAttr,
                      DataType dataType,
                      const Tensor<StorageType>& tensor,
                      int64_t uid)
{
    tensorAttr.data_type = dataType;
    tensorAttr.dims = tensor.dims();
    tensorAttr.strides = tensor.strides();
    tensorAttr.uid = uid;
}

// Runs the plan on tensors stored as StorageType with the node's compute type `computeType` and
// expects the result bit-identical to the reference called directly with ComputeType.
template <typename StorageType, typename ComputeType>
void expectPlanMatchesReference(DataType storageType, DataType computeType, ReductionMode mode)
{
    const std::vector<int64_t> xDims = {2, 3, 4, 4};
    const std::vector<int64_t> yDims = {2, 3, 1, 1};

    const unsigned int seed = getGlobalTestSeed();
    ReductionTensorBundle<StorageType> planTensorBundle(xDims, yDims, seed);
    ReductionTensorBundle<StorageType> directTensorBundle(xDims, yDims, seed);

    ReductionParams params;
    initTensorValues(params.xTensor, storageType, planTensorBundle.xTensor, 1);
    initTensorValues(params.yTensor, storageType, planTensorBundle.yTensor, 2);
    params.mode = mode;
    params.computeType = computeType;

    ReductionPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.yTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<StorageType, StorageType, ComputeType>(
        directTensorBundle.xTensor, directTensorBundle.yTensor, mode);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<StorageType> cpuRefOutputValidation(0.0f, 0.0f);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.yTensor, planTensorBundle.yTensor));
}

// A reduction graph whose x and y take the given storage types and whose node takes the given
// compute type.
flatbuffers::FlatBufferBuilder
    reductionGraphWithTypes(DataType xType, DataType yType, DataType computeType)
{
    auto spec = ReductionGraphSpec::packed(ReductionMode::ADD, {2, 3, 4, 5}, {2, 3, 1, 1}, xType);
    spec.yDataType = yType;
    spec.computeDataType = computeType;
    return createReductionGraph(spec);
}

} // namespace

TEST(TestReductionPlan, ExecutePlan)
{
    // Test that reduction plan actually calls CpuFpReferenceReduction::reduce
    // (or at least produces the same results).

    const std::vector<int64_t> xDims = {2, 3, 4, 4};
    const std::vector<int64_t> yDims = {2, 3, 1, 1};

    const unsigned int seed = getGlobalTestSeed();
    ReductionTensorBundle<float> planTensorBundle(xDims, yDims, seed);
    ReductionTensorBundle<float> directTensorBundle(xDims, yDims, seed);

    ReductionParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.yTensor, DataType::FLOAT, planTensorBundle.yTensor, 2);
    params.mode = ReductionMode::ADD;

    ReductionPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.yTensor.memory().hostData();

    CpuFpReferenceReduction::reduce<float, float, float>(
        directTensorBundle.xTensor, directTensorBundle.yTensor, ReductionMode::ADD);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(1e-5f, 1e-5f);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.yTensor, planTensorBundle.yTensor));
}

// Narrow storage types are converted to the compute type at load and back at store; the result
// equals the reference called with those storage types and the same compute type.
TEST(TestReductionPlan, ExecuteHalfStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ReductionMode::ADD);
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, float>(
        DataType::HALF, DataType::FLOAT, ReductionMode::NORM2);
}

TEST(TestReductionPlan, ExecuteBrainFloatStorageWithFloatCompute)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, float>(
        DataType::BFLOAT16, DataType::FLOAT, ReductionMode::AVG);
}

// The plan follows the node's compute type; it does not fix one.
TEST(TestReductionPlan, ExecuteFloatStorageWithDoubleCompute)
{
    expectPlanMatchesReference<float, double>(
        DataType::FLOAT, DataType::DOUBLE, ReductionMode::ADD);
    expectPlanMatchesReference<float, double>(
        DataType::FLOAT, DataType::DOUBLE, ReductionMode::MUL_NO_ZEROS);
}

TEST(TestReductionPlan, ExecuteHalfComputeRoundsEveryOperation)
{
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::half>(
        DataType::HALF, DataType::HALF, ReductionMode::ADD);
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::half>(
        DataType::HALF, DataType::HALF, ReductionMode::AMAX);
    expectPlanMatchesReference<hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::half>(
        DataType::HALF, DataType::HALF, ReductionMode::NORM2);
    expectPlanMatchesReference<hipdnn_data_sdk::types::bfloat16, hipdnn_data_sdk::types::bfloat16>(
        DataType::BFLOAT16, DataType::BFLOAT16, ReductionMode::NORM1);
}

TEST(TestReductionPlan, NotSetModeFailsSerialization)
{
    const std::vector<int64_t> xDims = {2, 3, 4, 4};
    const std::vector<int64_t> yDims = {2, 3, 1, 1};

    const unsigned int seed = getGlobalTestSeed();
    ReductionTensorBundle<float> tensorBundle(xDims, yDims, seed);

    auto graphTuple = buildReductionGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, hipdnn_frontend::ReductionMode::NOT_SET);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    EXPECT_FALSE(serErr.is_good());
}

TEST(TestReductionPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> xDims = {2, 3, 4, 4};
    const std::vector<int64_t> yDims = {2, 3, 1, 1};

    ReductionTensorBundle<float> tensorBundle(xDims, yDims, getGlobalTestSeed());

    auto graphTuple = buildReductionGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    // Correct case
    const ReductionPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Missing tensor in tensorMap
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(tensorMapCopy.begin());
    EXPECT_FALSE(planBuilder.isApplicable(graphWrap.getNode(0), tensorMapCopy));

    // Incompatible node type
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    auto graphPointwiseTuple = buildPointwiseUnaryGraph(dims,
                                                        dims,
                                                        DataType::FLOAT,
                                                        DataType::FLOAT,
                                                        DataType::FLOAT,
                                                        hipdnn_frontend::PointwiseMode::RELU_FWD,
                                                        1,
                                                        TensorLayout::NCHW);

    auto [serializedGraphPointwise, serErrPointwise]
        = std::get<0>(graphPointwiseTuple)->to_binary();
    ASSERT_TRUE(serErrPointwise.is_good()) << serErrPointwise.get_message();
    const GraphWrapper graphWrapPointwise(serializedGraphPointwise.data(),
                                          serializedGraphPointwise.size());
    EXPECT_FALSE(
        planBuilder.isApplicable(graphWrapPointwise.getNode(0), graphWrapPointwise.getTensorMap()));
}

// The builder asks the shared rule; the rule's own contract is tested with the rule.
TEST(TestReductionPlanBuilder, IsApplicableFollowsTheRule)
{
    const ReductionPlanBuilder planBuilder;

    struct Types
    {
        DataType x;
        DataType y;
        DataType compute;
    };

    const std::vector<Types> accepted
        = {{DataType::HALF, DataType::FLOAT, DataType::DOUBLE},
           {DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT},
           {DataType::FP8_E4M3, DataType::HALF, DataType::HALF},
           {DataType::BFLOAT16, DataType::FP8_E5M2, DataType::BFLOAT16}};
    for(const auto& types : accepted)
    {
        const auto builder = reductionGraphWithTypes(types.x, types.y, types.compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << types.x << " " << types.y << " " << types.compute;
    }

    const std::vector<Types> declined = {{DataType::INT8, DataType::INT8, DataType::FLOAT},
                                         {DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT},
                                         {DataType::FLOAT, DataType::FLOAT, DataType::INT32},
                                         {DataType::FLOAT, DataType::FLOAT, DataType::UNSET}};
    for(const auto& types : declined)
    {
        const auto builder = reductionGraphWithTypes(types.x, types.y, types.compute);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()))
            << types.x << " " << types.y << " " << types.compute;
    }
}

TEST(TestReductionPlanBuilder, BuildNodePlan)
{
    const ReductionPlanBuilder patient;

    // Correct case
    {
        const std::vector<int64_t> xDims = {2, 3, 4, 4};
        const std::vector<int64_t> yDims = {2, 3, 1, 1};

        ReductionTensorBundle<float> tensorBundle(xDims, yDims, getGlobalTestSeed());

        auto graphTuple = buildReductionGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

        const auto& graph = std::get<0>(graphTuple);
        auto [serializedGraph, serErr] = graph->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_NO_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)));
    }

    // Incompatible node type
    {
        const std::vector<int64_t> dims = {1, 3, 4, 4};
        auto graphTuple = buildPointwiseUnaryGraph(dims,
                                                   dims,
                                                   DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   hipdnn_frontend::PointwiseMode::RELU_FWD,
                                                   1,
                                                   TensorLayout::NCHW);

        const auto& graph = std::get<0>(graphTuple);
        auto [serializedGraph, serErr] = graph->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)), std::runtime_error);
    }
}

TEST(TestReductionPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> xDims = {2, 3, 4, 4};
    const std::vector<int64_t> yDims = {2, 3, 1, 1};

    ReductionTensorBundle<float> tensorBundle(xDims, yDims, getGlobalTestSeed());

    auto graphTuple = buildReductionGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    const ReductionPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<ReductionPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}
