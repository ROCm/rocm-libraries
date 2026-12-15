// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "MatmulGraphUtils.hpp"
#include "MatmulTensorBundles.hpp"
#include "PointwiseGraphUtils.hpp"
#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMatmul.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MatmulPlan.hpp>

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

// A hand-built matmul graph with an independent data type for every role, so combinations the
// frontend would never emit can still be put to isApplicable.
flatbuffers::FlatBufferBuilder
    buildRawMatmulGraph(DataType aType, DataType bType, DataType cType, DataType computeType)
{
    const std::vector<int64_t> aDims = {2, 3};
    const std::vector<int64_t> aStrides = {3, 1};
    const std::vector<int64_t> bDims = {3, 4};
    const std::vector<int64_t> bStrides = {4, 1};
    const std::vector<int64_t> cDims = {2, 4};
    const std::vector<int64_t> cStrides = {4, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder, 1, "a", aType, &aStrides, &aDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 2, "b", bType, &bStrides, &bDims));
    tensors.push_back(CreateTensorAttributesDirect(builder, 3, "c", cType, &cStrides, &cDims));
    const auto attributes = CreateMatmulAttributes(builder, 1, 2, 3);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "matmul", computeType, NodeAttributes::MatmulAttributes, attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "matmul_plan", computeType, computeType, aType, &tensors, &nodes));
    return builder;
}

bool isApplicableTo(const MatmulPlanBuilder& builder,
                    DataType aType,
                    DataType bType,
                    DataType cType,
                    DataType computeType)
{
    const auto graph = buildRawMatmulGraph(aType, bType, cType, computeType);
    const GraphWrapper graphWrap(graph.GetBufferPointer(), graph.GetSize());
    return builder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap());
}

flatbuffers::FlatBufferBuilder buildRawMatmulShapeGraph(const std::vector<int64_t>& aDims,
                                                        const std::vector<int64_t>& aStrides,
                                                        const std::vector<int64_t>& bDims,
                                                        const std::vector<int64_t>& bStrides,
                                                        const std::vector<int64_t>& cDims,
                                                        const std::vector<int64_t>& cStrides,
                                                        bool aRuntimePbv = false,
                                                        bool bBakedPbv = false,
                                                        bool cRuntimePbv = false,
                                                        bool omitAStrides = false)
{
    flatbuffers::FlatBufferBuilder builder;
    const Float32Value bakedZero(0.0f);
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   1,
                                                   "a",
                                                   DataType::FLOAT,
                                                   omitAStrides ? nullptr : &aStrides,
                                                   &aDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   flatbuffers::Offset<void>(),
                                                   aRuntimePbv));
    tensors.push_back(CreateTensorAttributesDirect(
        builder,
        2,
        "b",
        DataType::FLOAT,
        &bStrides,
        &bDims,
        false,
        bBakedPbv ? TensorValue::Float32Value : TensorValue::NONE,
        bBakedPbv ? builder.CreateStruct(bakedZero).Union() : flatbuffers::Offset<void>(),
        false));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   3,
                                                   "c",
                                                   DataType::FLOAT,
                                                   &cStrides,
                                                   &cDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   flatbuffers::Offset<void>(),
                                                   cRuntimePbv));
    const auto attributes = CreateMatmulAttributes(builder, 1, 2, 3);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, attributes.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "matmul_plan",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));
    return builder;
}

bool isApplicableShape(const MatmulPlanBuilder& builder,
                       const std::vector<int64_t>& aDims,
                       const std::vector<int64_t>& bDims,
                       const std::vector<int64_t>& cDims)
{
    const auto graph = buildRawMatmulShapeGraph(aDims,
                                                generateStrides(aDims),
                                                bDims,
                                                generateStrides(bDims),
                                                cDims,
                                                generateStrides(cDims));
    const GraphWrapper graphWrap(graph.GetBufferPointer(), graph.GetSize());
    return builder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap());
}

} // namespace

class TestMatmulPlan : public ::testing::Test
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

TEST_F(TestMatmulPlan, ExecutePlan)
{
    const std::vector<int64_t> aDims = {2, 3};
    const std::vector<int64_t> bDims = {3, 4};
    const std::vector<int64_t> cDims = {2, 4};

    const unsigned int seed = getGlobalTestSeed();
    MatmulTensorBundle<float> planTensorBundle(aDims, bDims, cDims, false, false, seed);
    MatmulTensorBundle<float> directTensorBundle(aDims, bDims, cDims, false, false, seed);

    MatmulParams params;
    initTensorValues(params.aTensor, DataType::FLOAT, planTensorBundle.aTensor, 1);
    initTensorValues(params.bTensor, DataType::FLOAT, planTensorBundle.bTensor, 2);
    initTensorValues(params.cTensor, DataType::FLOAT, planTensorBundle.cTensor, 3);

    MatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.aTensor.memory().hostData();
    variantPack[2] = planTensorBundle.bTensor.memory().hostData();
    variantPack[3] = planTensorBundle.cTensor.memory().hostData();

    CpuFpReferenceMatmul::matmul<float, float, float, float>(
        directTensorBundle.aTensor, directTensorBundle.bTensor, directTensorBundle.cTensor);

    patient.execute(variantPack);

    const auto tolerance
        = hipdnn_test_sdk::utilities::matmul::calculateMatmulTolerance<float, float, float>(
            planTensorBundle.aTensor, planTensorBundle.bTensor);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.cTensor, planTensorBundle.cTensor));
}

// Narrow operands in, a wider output: the plan converts at load and store, and must give the bits
// the storage-typed kernel gave.
TEST_F(TestMatmulPlan, ExecutePlanConvertsOperandsAndOutput)
{
    const std::vector<int64_t> aDims = {2, 2, 3};
    const std::vector<int64_t> bDims = {2, 3, 4};
    const std::vector<int64_t> cDims = {2, 2, 4};

    const unsigned int seed = getGlobalTestSeed();
    MatmulTensorBundle<half> planTensorBundle(aDims, bDims, cDims, false, false, seed);
    const MatmulTensorBundle<half> directTensorBundle(aDims, bDims, cDims, false, false, seed);
    Tensor<float> planOutput(cDims);
    Tensor<float> directOutput(cDims);

    MatmulParams params;
    initTensorValues(params.aTensor, DataType::HALF, planTensorBundle.aTensor, 1);
    initTensorValues(params.bTensor, DataType::HALF, planTensorBundle.bTensor, 2);
    initTensorValues(params.cTensor, DataType::FLOAT, planOutput, 3);
    params.computeType = DataType::FLOAT;

    MatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.aTensor.memory().hostData();
    variantPack[2] = planTensorBundle.bTensor.memory().hostData();
    variantPack[3] = planOutput.memory().hostData();

    CpuFpReferenceMatmul::matmul<half, half, float, float>(
        directTensorBundle.aTensor, directTensorBundle.bTensor, directOutput);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_TRUE(exact.allClose(directOutput, planOutput));
}

// The plan accumulates in the node's compute type, not in a type chosen by its template.
TEST_F(TestMatmulPlan, ExecutePlanFollowsNodeComputeType)
{
    const std::vector<int64_t> aDims = {3, 5};
    const std::vector<int64_t> bDims = {5, 4};
    const std::vector<int64_t> cDims = {3, 4};

    const unsigned int seed = getGlobalTestSeed();
    MatmulTensorBundle<float> planTensorBundle(aDims, bDims, cDims, false, false, seed);
    MatmulTensorBundle<float> directTensorBundle(aDims, bDims, cDims, false, false, seed);

    MatmulParams params;
    initTensorValues(params.aTensor, DataType::FLOAT, planTensorBundle.aTensor, 1);
    initTensorValues(params.bTensor, DataType::FLOAT, planTensorBundle.bTensor, 2);
    initTensorValues(params.cTensor, DataType::FLOAT, planTensorBundle.cTensor, 3);
    params.computeType = DataType::DOUBLE;

    MatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.aTensor.memory().hostData();
    variantPack[2] = planTensorBundle.bTensor.memory().hostData();
    variantPack[3] = planTensorBundle.cTensor.memory().hostData();

    CpuFpReferenceMatmul::matmul<float, float, float, double>(
        directTensorBundle.aTensor, directTensorBundle.bTensor, directTensorBundle.cTensor);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> exact(0.0F, 0.0F);
    EXPECT_TRUE(exact.allClose(directTensorBundle.cTensor, planTensorBundle.cTensor));
}

TEST(TestMatmulPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> aDims = {2, 2, 3};
    const std::vector<int64_t> bDims = {2, 3, 4};
    const std::vector<int64_t> cDims = {2, 2, 4};

    MatmulTensorBundle<float> tensorBundle(aDims, bDims, cDims, false, false, getGlobalTestSeed());

    auto graphTuple = buildMatmulGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    // Correct case
    const MatmulPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Missed tensor in tensorMap
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(2);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));

    // Uncompatible node type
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
        patient.isApplicable(graphWrapPointwise.getNode(0), graphWrapPointwise.getTensorMap()));
}

// The builder asks the shared rule: any float storage and any reference compute type, nothing
// else.
TEST(TestMatmulPlanBuilder, IsApplicableFollowsRule)
{
    const MatmulPlanBuilder patient;

    EXPECT_TRUE(
        isApplicableTo(patient, DataType::HALF, DataType::HALF, DataType::FLOAT, DataType::FLOAT));
    EXPECT_TRUE(isApplicableTo(
        patient, DataType::FLOAT, DataType::FLOAT, DataType::BFLOAT16, DataType::FLOAT));
    EXPECT_TRUE(isApplicableTo(
        patient, DataType::FP8_E4M3, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE));
    EXPECT_TRUE(
        isApplicableTo(patient, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::HALF));
    EXPECT_TRUE(isApplicableTo(
        patient, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16));

    EXPECT_FALSE(
        isApplicableTo(patient, DataType::INT8, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(
        patient, DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT, DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(
        patient, DataType::FLOAT, DataType::FLOAT, DataType::INT32, DataType::FLOAT));
    EXPECT_FALSE(isApplicableTo(
        patient, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32));
    EXPECT_FALSE(isApplicableTo(
        patient, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::UNSET));
}

TEST(TestMatmulPlanBuilder, BuildNodePlan)
{
    const MatmulPlanBuilder patient;

    // Correct case
    {
        const std::vector<int64_t> aDims = {2, 2, 3};
        const std::vector<int64_t> bDims = {2, 3, 4};
        const std::vector<int64_t> cDims = {2, 2, 4};

        MatmulTensorBundle<float> tensorBundle(
            aDims, bDims, cDims, false, false, getGlobalTestSeed());

        auto graphTuple = buildMatmulGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

        const auto& graph = std::get<0>(graphTuple);
        auto [serializedGraph, serErr] = graph->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_NO_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)));
    }

    // Uncompatible node type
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

TEST(TestMatmulPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> aDims = {2, 2, 3};
    const std::vector<int64_t> bDims = {2, 3, 4};
    const std::vector<int64_t> cDims = {2, 2, 4};

    MatmulTensorBundle<float> tensorBundle(aDims, bDims, cDims, false, false, getGlobalTestSeed());

    auto graphTuple = buildMatmulGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());

    const MatmulPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<MatmulPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestMatmulPlanBuilder, IsApplicableAcceptsRankSix)
{
    const MatmulPlanBuilder patient;
    EXPECT_TRUE(
        isApplicableShape(patient, {2, 3, 1, 4, 3, 2}, {2, 1, 5, 4, 2, 5}, {2, 3, 5, 4, 3, 5}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForRankTooSmall)
{
    const MatmulPlanBuilder patient;
    EXPECT_FALSE(isApplicableShape(patient, {2}, {2}, {2}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForRankMismatch)
{
    const MatmulPlanBuilder patient;
    EXPECT_FALSE(isApplicableShape(patient, {2, 3}, {2, 3, 4}, {2, 2, 4}));
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 4}, {4, 5}, {2, 3, 5}));
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 4}, {2, 4, 5}, {3, 5}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForKMismatch)
{
    const MatmulPlanBuilder patient;
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 5}, {2, 4, 6}, {2, 3, 6}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForBatchIncompatible)
{
    const MatmulPlanBuilder patient;
    EXPECT_FALSE(isApplicableShape(patient, {4, 3, 2}, {5, 2, 4}, {5, 3, 4}));
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 2}, {2, 2, 4}, {4, 3, 4}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForInvalidMN)
{
    const MatmulPlanBuilder patient;
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 2}, {2, 2, 4}, {2, 5, 4}));
    EXPECT_FALSE(isApplicableShape(patient, {2, 3, 2}, {2, 2, 4}, {2, 3, 5}));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForZeroDim)
{
    const MatmulPlanBuilder patient;
    const auto graphA = buildRawMatmulShapeGraph(
        {0, 3, 2}, {6, 2, 1}, {2, 2, 4}, {8, 4, 1}, {2, 3, 4}, {12, 4, 1});
    const GraphWrapper wrapA(graphA.GetBufferPointer(), graphA.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapA.getNode(0), wrapA.getTensorMap()));

    const auto graphM = buildRawMatmulShapeGraph(
        {2, 0, 2}, {0, 2, 1}, {2, 2, 4}, {8, 4, 1}, {2, 0, 4}, {0, 4, 1});
    const GraphWrapper wrapM(graphM.GetBufferPointer(), graphM.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapM.getNode(0), wrapM.getTensorMap()));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForMissingOrMismatchedStrides)
{
    const MatmulPlanBuilder patient;
    const auto omitted = buildRawMatmulShapeGraph(
        {2, 3}, {3, 1}, {3, 4}, {4, 1}, {2, 4}, {4, 1}, false, false, false, true);
    const GraphWrapper wrapOmitted(omitted.GetBufferPointer(), omitted.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapOmitted.getNode(0), wrapOmitted.getTensorMap()));

    const auto mismatched
        = buildRawMatmulShapeGraph({2, 3}, {3, 1}, {3, 4}, {4, 1, 1}, {2, 4}, {4, 1});
    const GraphWrapper wrapMismatched(mismatched.GetBufferPointer(), mismatched.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapMismatched.getNode(0), wrapMismatched.getTensorMap()));
}

TEST(TestMatmulPlanBuilder, IsApplicableReturnsFalseForPassByValueOperands)
{
    const MatmulPlanBuilder patient;
    const auto graphA = buildRawMatmulShapeGraph(
        {2, 3}, {3, 1}, {3, 4}, {4, 1}, {2, 4}, {4, 1}, true, false, false);
    const GraphWrapper wrapA(graphA.GetBufferPointer(), graphA.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapA.getNode(0), wrapA.getTensorMap()));

    const auto graphB = buildRawMatmulShapeGraph(
        {2, 3}, {3, 1}, {3, 4}, {4, 1}, {2, 4}, {4, 1}, false, true, false);
    const GraphWrapper wrapB(graphB.GetBufferPointer(), graphB.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapB.getNode(0), wrapB.getTensorMap()));

    const auto graphC = buildRawMatmulShapeGraph(
        {2, 3}, {3, 1}, {3, 4}, {4, 1}, {2, 4}, {4, 1}, false, false, true);
    const GraphWrapper wrapC(graphC.GetBufferPointer(), graphC.GetSize());
    EXPECT_FALSE(patient.isApplicable(wrapC.getNode(0), wrapC.getTensorMap()));
}
