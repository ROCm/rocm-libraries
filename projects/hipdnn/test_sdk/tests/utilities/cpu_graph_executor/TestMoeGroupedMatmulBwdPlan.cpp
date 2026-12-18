// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "MatmulGraphUtils.hpp"
#include "MatmulTensorBundles.hpp"
#include "MoeGroupedMatmulBwdGraphUtils.hpp"
#include "MoeGroupedMatmulBwdTensorBundles.hpp"
#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmulBwd.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulBwdPlan.hpp>

using namespace hipdnn_sdk_test_utils;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using hipdnn_data_sdk::types::half;

namespace
{

std::tuple<std::shared_ptr<hipdnn_frontend::graph::Graph>, std::unordered_map<int64_t, void*>>
    buildIncompatibleGraph()
{
    const std::vector<int64_t> aDims = {1, 1, 4, 2};
    const std::vector<int64_t> bDims = {1, 1, 2, 3};
    const std::vector<int64_t> cDims = {1, 1, 4, 3};
    static MatmulTensorBundle<float> s_matmulTensorBundle(aDims, bDims, cDims, false, false, 1);
    return buildMatmulGraph(s_matmulTensorBundle, DataType::FLOAT, DataType::FLOAT);
}

// A hand-built backward MoE graph with an independent data type for every role, so combinations
// the frontend would never emit can still be put to isApplicable.
flatbuffers::FlatBufferBuilder buildRawMoeBwdGraph(DataType doutputType,
                                                   DataType tokenType,
                                                   DataType firstTokenOffsetType,
                                                   DataType dweightType,
                                                   DataType computeType)
{
    const std::vector<int64_t> doutputDims = {1, 4, 5};
    const std::vector<int64_t> doutputStrides = {20, 5, 1};
    const std::vector<int64_t> tokenDims = {1, 4, 3};
    const std::vector<int64_t> tokenStrides = {12, 3, 1};
    const std::vector<int64_t> offsetDims = {2, 1, 1};
    const std::vector<int64_t> offsetStrides = {1, 1, 1};
    const std::vector<int64_t> dweightDims = {2, 3, 5};
    const std::vector<int64_t> dweightStrides = {15, 5, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 1, "doutput", doutputType, &doutputStrides, &doutputDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "token", tokenType, &tokenStrides, &tokenDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", firstTokenOffsetType, &offsetStrides, &offsetDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 4, "dweight", dweightType, &dweightStrides, &dweightDims));
    const auto attributes = CreateMoeGroupedMatmulBwdAttributes(builder, 1, 2, 3, 4);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul_bwd",
                                     computeType,
                                     NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "moe_bwd_plan", computeType, computeType, tokenType, &tensors, &nodes));
    return builder;
}

bool isApplicableTo(const MoeGroupedMatmulBwdPlanBuilder& builder,
                    DataType doutputType,
                    DataType tokenType,
                    DataType firstTokenOffsetType,
                    DataType dweightType,
                    DataType computeType)
{
    const auto graph = buildRawMoeBwdGraph(
        doutputType, tokenType, firstTokenOffsetType, dweightType, computeType);
    const GraphWrapper graphWrap(graph.GetBufferPointer(), graph.GetSize());
    return builder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap());
}

} // namespace

class TestMoeGroupedMatmulBwdPlan : public ::testing::Test
{
protected:
    template <typename T>
    static void
        initTensorValues(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensorAttr,
                         DataType dataType,
                         const Tensor<T>& tensor,
                         int64_t uid)
    {
        tensorAttr.data_type = dataType;
        tensorAttr.dims = tensor.dims();
        tensorAttr.strides = tensor.strides();
        tensorAttr.uid = uid;
    }
};

TEST_F(TestMoeGroupedMatmulBwdPlan, ExecutePlan)
{
    constexpr int64_t EXPERTS = 2;
    constexpr int64_t HIDDEN_K = 3;
    constexpr int64_t OUTPUT_N = 4;
    constexpr int64_t TOKEN_ROWS = 8;

    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulBwdTensorBundle<float> planTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);
    MoeGroupedMatmulBwdTensorBundle<float> directTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);

    MoeGroupedMatmulBwdParams params;
    initTensorValues(params.doutputTensor, DataType::FLOAT, planTensorBundle.doutputTensor, 1);
    initTensorValues(params.tokenTensor, DataType::FLOAT, planTensorBundle.tokenTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planTensorBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.dweightTensor, DataType::FLOAT, planTensorBundle.dweightTensor, 4);

    MoeGroupedMatmulBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.doutputTensor.memory().hostData();
    variantPack[2] = planTensorBundle.tokenTensor.memory().hostData();
    variantPack[3] = planTensorBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[4] = planTensorBundle.dweightTensor.memory().hostData();

    CpuFpReferenceMoeGroupedMatmulBwd::backward<float, float, float, float>(
        directTensorBundle.doutputTensor,
        directTensorBundle.tokenTensor,
        directTensorBundle.firstTokenOffsetTensor,
        directTensorBundle.dweightTensor);

    patient.execute(variantPack);

    const float tolerance = matmul::getTolerance<float>();
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(directTensorBundle.dweightTensor,
                                                planTensorBundle.dweightTensor));
}

// Narrow operands in, a wider dweight: the plan converts at load and store, and must give the
// bits the storage-typed kernel gave.
TEST_F(TestMoeGroupedMatmulBwdPlan, ExecutePlanConvertsOperandsAndOutput)
{
    constexpr int64_t EXPERTS = 2;
    constexpr int64_t HIDDEN_K = 3;
    constexpr int64_t OUTPUT_N = 4;
    constexpr int64_t TOKEN_ROWS = 8;

    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulBwdTensorBundle<half, float> planTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);
    MoeGroupedMatmulBwdTensorBundle<half, float> directTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);

    MoeGroupedMatmulBwdParams params;
    initTensorValues(params.doutputTensor, DataType::HALF, planTensorBundle.doutputTensor, 1);
    initTensorValues(params.tokenTensor, DataType::HALF, planTensorBundle.tokenTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planTensorBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.dweightTensor, DataType::FLOAT, planTensorBundle.dweightTensor, 4);
    params.computeType = DataType::FLOAT;

    MoeGroupedMatmulBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.doutputTensor.memory().hostData();
    variantPack[2] = planTensorBundle.tokenTensor.memory().hostData();
    variantPack[3] = planTensorBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[4] = planTensorBundle.dweightTensor.memory().hostData();

    CpuFpReferenceMoeGroupedMatmulBwd::backward<half, half, float, float>(
        directTensorBundle.doutputTensor,
        directTensorBundle.tokenTensor,
        directTensorBundle.firstTokenOffsetTensor,
        directTensorBundle.dweightTensor);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_TRUE(exact.allClose(directTensorBundle.dweightTensor, planTensorBundle.dweightTensor));
}

// The plan accumulates in the node's compute type, not in a type chosen by its template.
TEST_F(TestMoeGroupedMatmulBwdPlan, ExecutePlanFollowsNodeComputeType)
{
    constexpr int64_t EXPERTS = 2;
    constexpr int64_t HIDDEN_K = 3;
    constexpr int64_t OUTPUT_N = 4;
    constexpr int64_t TOKEN_ROWS = 8;

    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulBwdTensorBundle<float> planTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);
    MoeGroupedMatmulBwdTensorBundle<float> directTensorBundle(
        EXPERTS, HIDDEN_K, OUTPUT_N, TOKEN_ROWS, seed);

    MoeGroupedMatmulBwdParams params;
    initTensorValues(params.doutputTensor, DataType::FLOAT, planTensorBundle.doutputTensor, 1);
    initTensorValues(params.tokenTensor, DataType::FLOAT, planTensorBundle.tokenTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planTensorBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.dweightTensor, DataType::FLOAT, planTensorBundle.dweightTensor, 4);
    params.computeType = DataType::DOUBLE;

    MoeGroupedMatmulBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.doutputTensor.memory().hostData();
    variantPack[2] = planTensorBundle.tokenTensor.memory().hostData();
    variantPack[3] = planTensorBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[4] = planTensorBundle.dweightTensor.memory().hostData();

    CpuFpReferenceMoeGroupedMatmulBwd::backward<float, float, float, double>(
        directTensorBundle.doutputTensor,
        directTensorBundle.tokenTensor,
        directTensorBundle.firstTokenOffsetTensor,
        directTensorBundle.dweightTensor);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_TRUE(exact.allClose(directTensorBundle.dweightTensor, planTensorBundle.dweightTensor));
}

TEST(TestMoeGroupedMatmulBwdPlanBuilder, IsApplicable)
{
    MoeGroupedMatmulBwdTensorBundle<float> tensorBundle(2, 3, 4, 8, getGlobalTestSeed());

    auto graphTuple = buildMoeGroupedMatmulBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    // Correct case
    const MoeGroupedMatmulBwdPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Missing tensor in tensorMap
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(2);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));

    // Incompatible node type
    auto [serializedMatmulGraph, matmulSerErr] = std::get<0>(buildIncompatibleGraph())->to_binary();
    ASSERT_TRUE(matmulSerErr.is_good()) << matmulSerErr.get_message();
    const GraphWrapper matmulGraphWrap(serializedMatmulGraph.data(), serializedMatmulGraph.size());
    EXPECT_FALSE(patient.isApplicable(matmulGraphWrap.getNode(0), matmulGraphWrap.getTensorMap()));
}

// The builder asks the shared rule: any float storage and any reference compute type, INT32
// first_token_offset, nothing else.
TEST(TestMoeGroupedMatmulBwdPlanBuilder, IsApplicableFollowsRule)
{
    const MoeGroupedMatmulBwdPlanBuilder patient;

    EXPECT_TRUE(isApplicableTo(patient,
                               DataType::HALF,
                               DataType::HALF,
                               DataType::INT32,
                               DataType::FLOAT,
                               DataType::FLOAT));
    EXPECT_TRUE(isApplicableTo(patient,
                               DataType::FLOAT,
                               DataType::BFLOAT16,
                               DataType::INT32,
                               DataType::HALF,
                               DataType::DOUBLE));
    EXPECT_TRUE(isApplicableTo(patient,
                               DataType::FP8_E5M2,
                               DataType::FP8_E4M3,
                               DataType::INT32,
                               DataType::FLOAT,
                               DataType::HALF));

    EXPECT_FALSE(isApplicableTo(patient,
                                DataType::INT8,
                                DataType::FLOAT,
                                DataType::INT32,
                                DataType::FLOAT,
                                DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(patient,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(patient,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::INT32,
                                DataType::DOUBLE,
                                DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(patient,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::INT32,
                                DataType::FLOAT,
                                DataType::INT32));
}

TEST(TestMoeGroupedMatmulBwdPlanBuilder, IsApplicableRejectsInvalidShapesAndPassByValue)
{
    const MoeGroupedMatmulBwdPlanBuilder patient;

    const auto buildShapedGraph = [](const std::vector<int64_t>& doutputDims,
                                     const std::vector<int64_t>& tokenDims,
                                     const std::vector<int64_t>& offsetDims,
                                     const std::vector<int64_t>& dweightDims,
                                     const std::vector<int64_t>& dweightStrides,
                                     bool tokenPbv = false) {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> doutputStrides = generateStrides(doutputDims);
        const std::vector<int64_t> tokenStrides = generateStrides(tokenDims);
        const std::vector<int64_t> offsetStrides = generateStrides(offsetDims);

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 1, "doutput", DataType::FLOAT, &doutputStrides, &doutputDims));
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       2,
                                                       "token",
                                                       DataType::FLOAT,
                                                       &tokenStrides,
                                                       &tokenDims,
                                                       false,
                                                       TensorValue::NONE,
                                                       0,
                                                       tokenPbv));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 3, "first_token_offset", DataType::INT32, &offsetStrides, &offsetDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 4, "dweight", DataType::FLOAT, &dweightStrides, &dweightDims));
        const auto attributes = CreateMoeGroupedMatmulBwdAttributes(builder, 1, 2, 3, 4);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "moe_grouped_matmul_bwd",
                                         DataType::FLOAT,
                                         NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                         attributes.Union()));
        builder.Finish(CreateGraphDirect(builder,
                                         "moe_bwd_plan",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes));
        return builder;
    };

    // Valid baseline.
    {
        const auto g = buildShapedGraph({1, 4, 5}, {1, 4, 3}, {2, 1, 1}, {2, 3, 5}, {15, 5, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Rank != 3.
    {
        const auto g = buildShapedGraph({4, 5}, {1, 4, 3}, {2, 1, 1}, {2, 3, 5}, {15, 5, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Mismatched stride rank.
    {
        const auto g = buildShapedGraph({1, 4, 5}, {1, 4, 3}, {2, 1, 1}, {2, 3, 5}, {5, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Expert count mismatch.
    {
        const auto g = buildShapedGraph({1, 4, 5}, {1, 4, 3}, {4, 1, 1}, {2, 3, 5}, {15, 5, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Token/doutput row mismatch.
    {
        const auto g = buildShapedGraph({1, 5, 5}, {1, 4, 3}, {2, 1, 1}, {2, 3, 5}, {15, 5, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Runtime PBV operand.
    {
        const auto g
            = buildShapedGraph({1, 4, 5}, {1, 4, 3}, {2, 1, 1}, {2, 3, 5}, {15, 5, 1}, true);
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestMoeGroupedMatmulBwdPlanBuilder, IsApplicableRejectsNegativeRoutingStrides)
{
    const MoeGroupedMatmulBwdPlanBuilder patient;

    const auto buildWithOffsetStrides = [](const std::vector<int64_t>& offsetStrides) {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> doutputDims = {1, 4, 5};
        const std::vector<int64_t> doutputStrides = {20, 5, 1};
        const std::vector<int64_t> tokenDims = {1, 4, 3};
        const std::vector<int64_t> tokenStrides = {12, 3, 1};
        const std::vector<int64_t> offsetDims = {2, 1, 1};
        const std::vector<int64_t> dweightDims = {2, 3, 5};
        const std::vector<int64_t> dweightStrides = {15, 5, 1};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 1, "doutput", DataType::FLOAT, &doutputStrides, &doutputDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 2, "token", DataType::FLOAT, &tokenStrides, &tokenDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 3, "first_token_offset", DataType::INT32, &offsetStrides, &offsetDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 4, "dweight", DataType::FLOAT, &dweightStrides, &dweightDims));
        const auto attributes = CreateMoeGroupedMatmulBwdAttributes(builder, 1, 2, 3, 4);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "moe_grouped_matmul_bwd",
                                         DataType::FLOAT,
                                         NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                         attributes.Union()));
        builder.Finish(CreateGraphDirect(builder,
                                         "moe_bwd_plan",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes));
        return builder;
    };

    // Positive baseline.
    {
        const auto g = buildWithOffsetStrides({1, 1, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Negative first_token_offset stride.
    {
        const auto g = buildWithOffsetStrides({-1, 1, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestMoeGroupedMatmulBwdPlanBuilder, BuildNodePlan)
{
    const MoeGroupedMatmulBwdPlanBuilder patient;

    // Correct case
    {
        MoeGroupedMatmulBwdTensorBundle<float> tensorBundle(2, 3, 4, 8, getGlobalTestSeed());
        auto graphTuple
            = buildMoeGroupedMatmulBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
        const auto& graph = std::get<0>(graphTuple);
        auto [serializedGraph, serErr] = graph->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_NO_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)));
    }

    // Incompatible node type
    {
        auto [serializedGraph, serErr] = std::get<0>(buildIncompatibleGraph())->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)), std::runtime_error);
    }
}

TEST(TestMoeGroupedMatmulBwdPlanBuilder, PlanConstruction)
{
    MoeGroupedMatmulBwdTensorBundle<float> tensorBundle(2, 3, 4, 8, getGlobalTestSeed());
    auto graphTuple = buildMoeGroupedMatmulBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    const MoeGroupedMatmulBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<MoeGroupedMatmulBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}
