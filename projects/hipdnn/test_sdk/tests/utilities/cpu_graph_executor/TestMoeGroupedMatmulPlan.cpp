// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "MoeGroupedMatmulTensorBundles.hpp"
#include "PointwiseGraphUtils.hpp"
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/MoeGroupedMatmulValidation.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/MoeGroupedMatmulAttributes.hpp>
#include <hipdnn_frontend/node/MoeGroupedMatmulNode.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulPlan.hpp>

using namespace hipdnn_sdk_test_utils;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using hipdnn_data_sdk::types::half;

namespace
{

// A hand-built FlatBuffers graph with independent knobs for every field the
// shared routing contract inspects, so malformed configurations the frontend
// packer would never emit can still be exercised against isApplicable.
flatbuffers::FlatBufferBuilder buildRawMoeGraph(MoeGroupedMatmulMode mode,
                                                int32_t topK,
                                                bool includeTokenIndex,
                                                bool includeTokenKs,
                                                DataType tokenDataType = DataType::FLOAT,
                                                DataType weightDataType = DataType::FLOAT,
                                                DataType outputDataType = DataType::FLOAT,
                                                DataType firstTokenOffsetDataType = DataType::INT32,
                                                DataType computeDataType = DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<TensorAttributes>> tensorAttributes;

    const std::vector<int64_t> tokenDims = {1, 4, 3};
    const std::vector<int64_t> tokenStrides = {12, 3, 1};
    const std::vector<int64_t> weightDims = {2, 3, 5};
    const std::vector<int64_t> weightStrides = {15, 5, 1};
    const std::vector<int64_t> routingDims = {2, 1, 1};
    const std::vector<int64_t> routingStrides = {1, 1, 1};
    const std::vector<int64_t> indexDims = {1, 4, 1};
    const std::vector<int64_t> indexStrides = {4, 1, 1};
    const std::vector<int64_t> outputDims = {1, 4, 5};
    const std::vector<int64_t> outputStrides = {20, 5, 1};

    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, 1, "token", tokenDataType, &tokenStrides, &tokenDims));
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, 2, "weight", weightDataType, &weightStrides, &weightDims));
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", firstTokenOffsetDataType, &routingStrides, &routingDims));
    if(includeTokenIndex)
    {
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, 4, "token_index", DataType::INT32, &indexStrides, &indexDims));
    }
    if(includeTokenKs)
    {
        tensorAttributes.push_back(CreateTensorAttributesDirect(
            builder, 5, "token_ks", DataType::INT32, &indexStrides, &indexDims));
    }
    tensorAttributes.push_back(CreateTensorAttributesDirect(
        builder, 6, "output", outputDataType, &outputStrides, &outputDims));

    const auto moeAttributes = CreateMoeGroupedMatmulAttributes(
        builder,
        1,
        2,
        3,
        includeTokenIndex ? ::flatbuffers::Optional<int64_t>(4) : ::flatbuffers::nullopt,
        includeTokenKs ? ::flatbuffers::Optional<int64_t>(5) : ::flatbuffers::nullopt,
        6,
        mode,
        topK);

    std::vector<::flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul",
                                     computeDataType,
                                     NodeAttributes::MoeGroupedMatmulAttributes,
                                     moeAttributes.Union()));

    const auto graphOffset = CreateGraphDirect(builder,
                                               "test",
                                               computeDataType,
                                               computeDataType,
                                               computeDataType,
                                               &tensorAttributes,
                                               &nodes);
    builder.Finish(graphOffset);
    return builder;
}

hipdnn_frontend::graph::MoeGroupedMatmulAttributes validFrontendAttributes()
{
    hipdnn_frontend::graph::MoeGroupedMatmulAttributes attrs;

    const auto token = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    token->set_uid(1)
        .set_dim({1, 4, 3})
        .set_stride({12, 3, 1})
        .set_data_type(hipdnn_frontend::DataType::FLOAT);
    attrs.set_token(token);

    const auto weight = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    weight->set_uid(2)
        .set_dim({2, 3, 5})
        .set_stride({15, 5, 1})
        .set_data_type(hipdnn_frontend::DataType::FLOAT);
    attrs.set_weight(weight);

    const auto firstTokenOffset = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    firstTokenOffset->set_uid(3).set_dim({2, 1, 1}).set_stride({1, 1, 1}).set_data_type(
        hipdnn_frontend::DataType::INT32);
    attrs.set_first_token_offset(firstTokenOffset);

    const auto output = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    output->set_uid(6)
        .set_dim({1, 4, 5})
        .set_stride({20, 5, 1})
        .set_data_type(hipdnn_frontend::DataType::FLOAT);
    attrs.set_output(output);

    attrs.set_compute_data_type(hipdnn_frontend::DataType::FLOAT);
    return attrs;
}

std::shared_ptr<hipdnn_frontend::graph::TensorAttributes>
    makeRoutingTensor(int64_t uid,
                      hipdnn_frontend::DataType dataType = hipdnn_frontend::DataType::INT32)
{
    auto tensor = std::make_shared<hipdnn_frontend::graph::TensorAttributes>();
    tensor->set_uid(uid).set_dim({1, 4, 1}).set_stride({4, 1, 1}).set_data_type(dataType);
    return tensor;
}

} // namespace

class TestMoeGroupedMatmulPlan : public ::testing::Test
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

TEST_F(TestMoeGroupedMatmulPlan, ExecutePlanNoneMode)
{
    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulTensorBundle<float> planBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);
    MoeGroupedMatmulTensorBundle<float> directBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);

    MoeGroupedMatmulParams params;
    initTensorValues(params.tokenTensor, DataType::FLOAT, planBundle.tokenTensor, 1);
    initTensorValues(params.weightTensor, DataType::FLOAT, planBundle.weightTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.outputTensor, DataType::FLOAT, planBundle.outputTensor, 6);
    params.mode = MoeGroupedMatmulMode::NONE;
    params.topK = 0;

    MoeGroupedMatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planBundle.tokenTensor.memory().hostData();
    variantPack[2] = planBundle.weightTensor.memory().hostData();
    variantPack[3] = planBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[6] = planBundle.outputTensor.memory().hostData();

    patient.execute(variantPack);

    CpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
        directBundle.tokenTensor,
        directBundle.weightTensor,
        directBundle.firstTokenOffsetTensor,
        directBundle.outputTensor,
        MoeGroupedMatmulMode::NONE,
        0);

    const CpuFpReferenceValidation<float> validator(0.0F, 0.0F);
    EXPECT_TRUE(validator.allClose(directBundle.outputTensor, planBundle.outputTensor));
}

TEST_F(TestMoeGroupedMatmulPlan, ExecutePlanGatherMode)
{
    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulTensorBundle<float> planBundle(
        2, 3, 4, 5, 7, MoeGroupedMatmulMode::GATHER, 0, seed);
    MoeGroupedMatmulTensorBundle<float> directBundle(
        2, 3, 4, 5, 7, MoeGroupedMatmulMode::GATHER, 0, seed);

    MoeGroupedMatmulParams params;
    initTensorValues(params.tokenTensor, DataType::FLOAT, planBundle.tokenTensor, 1);
    initTensorValues(params.weightTensor, DataType::FLOAT, planBundle.weightTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planBundle.firstTokenOffsetTensor, 3);
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT tokenIndexAttr;
    initTensorValues(tokenIndexAttr, DataType::INT32, *planBundle.tokenIndexTensor, 4);
    params.tokenIndexTensor = tokenIndexAttr;
    initTensorValues(params.outputTensor, DataType::FLOAT, planBundle.outputTensor, 6);
    params.mode = MoeGroupedMatmulMode::GATHER;
    params.topK = 0;

    MoeGroupedMatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planBundle.tokenTensor.memory().hostData();
    variantPack[2] = planBundle.weightTensor.memory().hostData();
    variantPack[3] = planBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[4] = planBundle.tokenIndexTensor->memory().hostData();
    variantPack[6] = planBundle.outputTensor.memory().hostData();

    patient.execute(variantPack);

    CpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
        directBundle.tokenTensor,
        directBundle.weightTensor,
        directBundle.firstTokenOffsetTensor,
        directBundle.outputTensor,
        MoeGroupedMatmulMode::GATHER,
        0,
        &(*directBundle.tokenIndexTensor));

    const CpuFpReferenceValidation<float> validator(0.0F, 0.0F);
    EXPECT_TRUE(validator.allClose(directBundle.outputTensor, planBundle.outputTensor));
}

TEST_F(TestMoeGroupedMatmulPlan, ExecutePlanScatterMode)
{
    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulTensorBundle<float> planBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::SCATTER, 2, seed);
    MoeGroupedMatmulTensorBundle<float> directBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::SCATTER, 2, seed);

    MoeGroupedMatmulParams params;
    initTensorValues(params.tokenTensor, DataType::FLOAT, planBundle.tokenTensor, 1);
    initTensorValues(params.weightTensor, DataType::FLOAT, planBundle.weightTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planBundle.firstTokenOffsetTensor, 3);
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT tokenIndexAttr;
    initTensorValues(tokenIndexAttr, DataType::INT32, *planBundle.tokenIndexTensor, 4);
    params.tokenIndexTensor = tokenIndexAttr;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT tokenKsAttr;
    initTensorValues(tokenKsAttr, DataType::INT32, *planBundle.tokenKsTensor, 5);
    params.tokenKsTensor = tokenKsAttr;
    initTensorValues(params.outputTensor, DataType::FLOAT, planBundle.outputTensor, 6);
    params.mode = MoeGroupedMatmulMode::SCATTER;
    params.topK = 2;

    MoeGroupedMatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planBundle.tokenTensor.memory().hostData();
    variantPack[2] = planBundle.weightTensor.memory().hostData();
    variantPack[3] = planBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[4] = planBundle.tokenIndexTensor->memory().hostData();
    variantPack[5] = planBundle.tokenKsTensor->memory().hostData();
    variantPack[6] = planBundle.outputTensor.memory().hostData();

    patient.execute(variantPack);

    CpuFpReferenceMoeGroupedMatmul::forward<float, float, float, float>(
        directBundle.tokenTensor,
        directBundle.weightTensor,
        directBundle.firstTokenOffsetTensor,
        directBundle.outputTensor,
        MoeGroupedMatmulMode::SCATTER,
        2,
        &(*directBundle.tokenIndexTensor),
        &(*directBundle.tokenKsTensor));

    const CpuFpReferenceValidation<float> validator(0.0F, 0.0F);
    EXPECT_TRUE(validator.allClose(directBundle.outputTensor, planBundle.outputTensor));
}

// Narrow operands in, a wider output: the plan converts at load and store, and must give the bits
// the storage-typed kernel gave.
TEST_F(TestMoeGroupedMatmulPlan, ExecutePlanConvertsOperandsAndOutput)
{
    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulTensorBundle<half> planBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);
    const MoeGroupedMatmulTensorBundle<half> directBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);
    Tensor<float> planOutput(planBundle.outputTensor.dims());
    Tensor<float> directOutput(directBundle.outputTensor.dims());

    MoeGroupedMatmulParams params;
    initTensorValues(params.tokenTensor, DataType::HALF, planBundle.tokenTensor, 1);
    initTensorValues(params.weightTensor, DataType::HALF, planBundle.weightTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.outputTensor, DataType::FLOAT, planOutput, 6);
    params.mode = MoeGroupedMatmulMode::NONE;
    params.topK = 0;
    params.computeType = DataType::FLOAT;

    MoeGroupedMatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planBundle.tokenTensor.memory().hostData();
    variantPack[2] = planBundle.weightTensor.memory().hostData();
    variantPack[3] = planBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[6] = planOutput.memory().hostData();

    patient.execute(variantPack);

    CpuFpReferenceMoeGroupedMatmul::forward<half, half, float, float>(
        directBundle.tokenTensor,
        directBundle.weightTensor,
        directBundle.firstTokenOffsetTensor,
        directOutput,
        MoeGroupedMatmulMode::NONE,
        0);

    const CpuFpReferenceValidation<float> validator(0.0F, 0.0F);
    EXPECT_TRUE(validator.allClose(directOutput, planOutput));
}

// The plan accumulates in the node's compute type, not in a type chosen by its template.
TEST_F(TestMoeGroupedMatmulPlan, ExecutePlanFollowsNodeComputeType)
{
    const unsigned int seed = getGlobalTestSeed();
    MoeGroupedMatmulTensorBundle<float> planBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);
    MoeGroupedMatmulTensorBundle<float> directBundle(
        2, 3, 4, 6, 6, MoeGroupedMatmulMode::NONE, 0, seed);

    MoeGroupedMatmulParams params;
    initTensorValues(params.tokenTensor, DataType::FLOAT, planBundle.tokenTensor, 1);
    initTensorValues(params.weightTensor, DataType::FLOAT, planBundle.weightTensor, 2);
    initTensorValues(
        params.firstTokenOffsetTensor, DataType::INT32, planBundle.firstTokenOffsetTensor, 3);
    initTensorValues(params.outputTensor, DataType::FLOAT, planBundle.outputTensor, 6);
    params.mode = MoeGroupedMatmulMode::NONE;
    params.topK = 0;
    params.computeType = DataType::DOUBLE;

    MoeGroupedMatmulPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planBundle.tokenTensor.memory().hostData();
    variantPack[2] = planBundle.weightTensor.memory().hostData();
    variantPack[3] = planBundle.firstTokenOffsetTensor.memory().hostData();
    variantPack[6] = planBundle.outputTensor.memory().hostData();

    patient.execute(variantPack);

    CpuFpReferenceMoeGroupedMatmul::forward<float, float, float, double>(
        directBundle.tokenTensor,
        directBundle.weightTensor,
        directBundle.firstTokenOffsetTensor,
        directBundle.outputTensor,
        MoeGroupedMatmulMode::NONE,
        0);

    const CpuFpReferenceValidation<float> validator(0.0F, 0.0F);
    EXPECT_TRUE(validator.allClose(directBundle.outputTensor, planBundle.outputTensor));
}

TEST(TestMoeGroupedMatmulPlanBuilder, IsApplicableAcceptsEveryValidMode)
{
    const MoeGroupedMatmulPlanBuilder patient;

    for(const auto mode :
        {MoeGroupedMatmulMode::NONE, MoeGroupedMatmulMode::GATHER, MoeGroupedMatmulMode::SCATTER})
    {
        const auto builder = createValidMoeGroupedMatmulGraph(mode);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()))
            << "mode=" << static_cast<int>(mode);
    }
}

// The builder asks the shared rule, so mixed float storage and any reference compute type are
// accepted without a registration per combination.
TEST(TestMoeGroupedMatmulPlanBuilder, IsApplicableAcceptsMixedFloatTypes)
{
    const MoeGroupedMatmulPlanBuilder patient;

    const auto mixed = buildRawMoeGraph(MoeGroupedMatmulMode::NONE,
                                        0,
                                        false,
                                        false,
                                        DataType::HALF,
                                        DataType::FLOAT,
                                        DataType::BFLOAT16,
                                        DataType::INT32,
                                        DataType::DOUBLE);
    const GraphWrapper mixedWrap(mixed.GetBufferPointer(), mixed.GetSize());
    EXPECT_TRUE(patient.isApplicable(mixedWrap.getNode(0), mixedWrap.getTensorMap()));

    const auto fp8 = buildRawMoeGraph(MoeGroupedMatmulMode::NONE,
                                      0,
                                      false,
                                      false,
                                      DataType::FP8_E4M3,
                                      DataType::FP8_E5M2,
                                      DataType::FLOAT,
                                      DataType::INT32,
                                      DataType::HALF);
    const GraphWrapper fp8Wrap(fp8.GetBufferPointer(), fp8.GetSize());
    EXPECT_TRUE(patient.isApplicable(fp8Wrap.getNode(0), fp8Wrap.getTensorMap()));
}

TEST(TestMoeGroupedMatmulPlanBuilder, IsApplicableRejectsInvalidConfigurations)
{
    const MoeGroupedMatmulPlanBuilder floatPatient;

    // Compute type outside the rule.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::NONE,
                                              0,
                                              false,
                                              false,
                                              DataType::FLOAT,
                                              DataType::FLOAT,
                                              DataType::FLOAT,
                                              DataType::INT32,
                                              DataType::INT32);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Token type outside the rule.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::NONE,
                                              0,
                                              false,
                                              false,
                                              DataType::INT8,
                                              DataType::FLOAT,
                                              DataType::FLOAT);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Erased tensor UID.
    {
        const auto builder = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::NONE);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        auto tensorMapCopy = graphWrap.getTensorMap();
        tensorMapCopy.erase(2);
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
    }

    // Incompatible node type.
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
        auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // NONE mode carrying a token_index UID.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::NONE, 0, true, false);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // GATHER mode missing token_index.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::GATHER, 0, false, false);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // GATHER mode with top_k != 0.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::GATHER, 1, true, false);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // SCATTER mode missing token_ks.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::SCATTER, 2, true, false);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // SCATTER with top_k == 0.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::SCATTER, 0, true, true);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Non-INT32 first_token_offset.
    {
        const auto builder = buildRawMoeGraph(MoeGroupedMatmulMode::NONE,
                                              0,
                                              false,
                                              false,
                                              DataType::FLOAT,
                                              DataType::FLOAT,
                                              DataType::FLOAT,
                                              DataType::FLOAT);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(floatPatient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestMoeGroupedMatmulPlanBuilder, IsApplicableRejectsInvalidShapesAndPassByValue)
{
    const MoeGroupedMatmulPlanBuilder patient;

    const auto buildShapedGraph = [](const std::vector<int64_t>& tokenDims,
                                     const std::vector<int64_t>& tokenStrides,
                                     const std::vector<int64_t>& weightDims,
                                     const std::vector<int64_t>& offsetDims,
                                     const std::vector<int64_t>& outputDims,
                                     MoeGroupedMatmulMode mode = MoeGroupedMatmulMode::NONE,
                                     bool tokenPbv = false) {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> weightStrides = generateStrides(weightDims);
        const std::vector<int64_t> offsetStrides = generateStrides(offsetDims);
        const std::vector<int64_t> outputStrides = generateStrides(outputDims);

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       1,
                                                       "token",
                                                       DataType::FLOAT,
                                                       &tokenStrides,
                                                       &tokenDims,
                                                       false,
                                                       TensorValue::NONE,
                                                       0,
                                                       tokenPbv));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 2, "weight", DataType::FLOAT, &weightStrides, &weightDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 3, "first_token_offset", DataType::INT32, &offsetStrides, &offsetDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 6, "output", DataType::FLOAT, &outputStrides, &outputDims));
        const auto moeAttrs = CreateMoeGroupedMatmulAttributes(
            builder, 1, 2, 3, flatbuffers::nullopt, flatbuffers::nullopt, 6, mode, 0);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "moe_grouped_matmul",
                                         DataType::FLOAT,
                                         NodeAttributes::MoeGroupedMatmulAttributes,
                                         moeAttrs.Union()));
        builder.Finish(CreateGraphDirect(
            builder, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
        return builder;
    };

    // Valid baseline.
    {
        const auto g = buildShapedGraph({1, 4, 3}, {12, 3, 1}, {2, 3, 5}, {2, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Rank != 3.
    {
        const auto g = buildShapedGraph({4, 3}, {3, 1}, {2, 3, 5}, {2, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Mismatched stride rank.
    {
        const auto g = buildShapedGraph({1, 4, 3}, {3, 1}, {2, 3, 5}, {2, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Non-singleton leading dim on token.
    {
        const auto g = buildShapedGraph({2, 4, 3}, {12, 3, 1}, {2, 3, 5}, {2, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // K mismatch.
    {
        const auto g = buildShapedGraph({1, 4, 3}, {12, 3, 1}, {2, 4, 5}, {2, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Offset count not a multiple of expert count.
    {
        const auto g = buildShapedGraph({1, 4, 3}, {12, 3, 1}, {2, 3, 5}, {3, 1, 1}, {1, 4, 5});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    // Runtime PBV operand.
    {
        const auto g = buildShapedGraph({1, 4, 3},
                                        {12, 3, 1},
                                        {2, 3, 5},
                                        {2, 1, 1},
                                        {1, 4, 5},
                                        MoeGroupedMatmulMode::NONE,
                                        true);
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestMoeGroupedMatmulPlanBuilder, IsApplicableRejectsNegativeRoutingStrides)
{
    const MoeGroupedMatmulPlanBuilder patient;

    const auto buildWithRoutingStrides = [](MoeGroupedMatmulMode mode,
                                            int32_t topK,
                                            const std::vector<int64_t>& offsetStrides,
                                            bool includeTokenIndex,
                                            const std::vector<int64_t>& indexStrides,
                                            bool includeTokenKs,
                                            const std::vector<int64_t>& ksStrides) {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> tokenDims = {1, 4, 3};
        const std::vector<int64_t> tokenStrides = {12, 3, 1};
        const std::vector<int64_t> weightDims = {2, 3, 5};
        const std::vector<int64_t> weightStrides = {15, 5, 1};
        const std::vector<int64_t> offsetDims = {2, 1, 1};
        const std::vector<int64_t> routingDims = {1, 4, 1};
        const std::vector<int64_t> outputDims = {1, 4, 5};
        const std::vector<int64_t> outputStrides = {20, 5, 1};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 1, "token", DataType::FLOAT, &tokenStrides, &tokenDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 2, "weight", DataType::FLOAT, &weightStrides, &weightDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 3, "first_token_offset", DataType::INT32, &offsetStrides, &offsetDims));
        if(includeTokenIndex)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                builder, 4, "token_index", DataType::INT32, &indexStrides, &routingDims));
        }
        if(includeTokenKs)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                builder, 5, "token_ks", DataType::INT32, &ksStrides, &routingDims));
        }
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 6, "output", DataType::FLOAT, &outputStrides, &outputDims));

        const auto moeAttrs = CreateMoeGroupedMatmulAttributes(
            builder,
            1,
            2,
            3,
            includeTokenIndex ? ::flatbuffers::Optional<int64_t>(4) : ::flatbuffers::nullopt,
            includeTokenKs ? ::flatbuffers::Optional<int64_t>(5) : ::flatbuffers::nullopt,
            6,
            mode,
            topK);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "moe_grouped_matmul",
                                         DataType::FLOAT,
                                         NodeAttributes::MoeGroupedMatmulAttributes,
                                         moeAttrs.Union()));
        builder.Finish(CreateGraphDirect(
            builder, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
        return builder;
    };

    // Positive baselines.
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::GATHER, 0, {1, 1, 1}, true, {4, 1, 1}, false, {});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::SCATTER, 2, {1, 1, 1}, true, {4, 1, 1}, true, {4, 1, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Negative first_token_offset stride.
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::NONE, 0, {-1, 1, 1}, false, {}, false, {});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Negative token_index stride in GATHER and SCATTER.
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::GATHER, 0, {1, 1, 1}, true, {1, -1, 1}, false, {});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::SCATTER, 2, {1, 1, 1}, true, {1, -1, 1}, true, {4, 1, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Negative token_ks stride in SCATTER.
    {
        const auto g = buildWithRoutingStrides(
            MoeGroupedMatmulMode::SCATTER, 2, {1, 1, 1}, true, {4, 1, 1}, true, {1, -1, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestMoeGroupedMatmulPlanBuilder, BuildNodePlan)
{
    const MoeGroupedMatmulPlanBuilder patient;

    // Correct case.
    {
        const auto builder = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::SCATTER);
        const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_NO_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)));
    }

    // Incompatible node type.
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
        auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const GraphWrapper graphWrap(serializedGraph.data(), serializedGraph.size());
        EXPECT_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)), std::runtime_error);
    }
}

TEST(TestMoeGroupedMatmulPlanBuilder, PlanConstruction)
{
    const auto builder = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::SCATTER);
    const GraphWrapper graphWrap(builder.GetBufferPointer(), builder.GetSize());

    const MoeGroupedMatmulPlanBuilder patient;
    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<MoeGroupedMatmulPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

// Compare frontend validation with the shared FlatBuffers routing contract.
// `nodeAccepts` and `contractAccepts` record their intentional differences.
TEST(TestMoeGroupedMatmulPlanBuilder, RoutingContractMatchesFrontendNode)
{
    using hipdnn_flatbuffers_sdk::utilities::checkMoeGroupedMatmulRouting;
    using hipdnn_flatbuffers_sdk::utilities::MoeGroupedMatmulRouting;
    using FrontendMode = hipdnn_frontend::MoeGroupedMatmulMode;

    // validFrontendAttributes() carries a weight of {E=2, K=3, N=5}, so the
    // contract side always sees expertCount == 2.
    constexpr int64_t EXPERT_COUNT = 2;

    struct ParityCase
    {
        const char* name;
        void (*configure)(hipdnn_frontend::graph::MoeGroupedMatmulAttributes&);
        MoeGroupedMatmulRouting routing;
        bool nodeAccepts;
        bool contractAccepts;
    };

    const auto routingOf = [](MoeGroupedMatmulMode mode,
                              bool hasTokenIndex,
                              bool hasTokenKs,
                              int32_t topK,
                              DataType firstTokenOffsetDataType = DataType::INT32,
                              DataType tokenIndexDataType = DataType::INT32,
                              DataType tokenKsDataType = DataType::INT32) {
        return MoeGroupedMatmulRouting{mode,
                                       hasTokenIndex,
                                       hasTokenKs,
                                       firstTokenOffsetDataType,
                                       hasTokenIndex ? tokenIndexDataType : DataType::UNSET,
                                       hasTokenKs ? tokenKsDataType : DataType::UNSET,
                                       topK,
                                       EXPERT_COUNT};
    };

    const std::vector<ParityCase> cases = {
        {"ValidNone",
         [](auto& attrs) { attrs.set_mode(FrontendMode::NONE); },
         routingOf(MoeGroupedMatmulMode::NONE, false, false, 0),
         true,
         true},
        {"ValidGather",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::GATHER);
             attrs.set_token_index(makeRoutingTensor(4));
         },
         routingOf(MoeGroupedMatmulMode::GATHER, true, false, 0),
         true,
         true},
        {"ValidScatter",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::SCATTER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_token_ks(makeRoutingTensor(5));
             attrs.set_top_k(2);
         },
         routingOf(MoeGroupedMatmulMode::SCATTER, true, true, 2),
         true,
         true},
        {"GatherWithoutTokenIndex",
         [](auto& attrs) { attrs.set_mode(FrontendMode::GATHER); },
         routingOf(MoeGroupedMatmulMode::GATHER, false, false, 0),
         false,
         false},
        {"GatherWithFloatTokenIndex",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::GATHER);
             attrs.set_token_index(makeRoutingTensor(4, hipdnn_frontend::DataType::FLOAT));
         },
         routingOf(MoeGroupedMatmulMode::GATHER, true, false, 0, DataType::INT32, DataType::FLOAT),
         false,
         false},
        {"ScatterWithFloatTokenKs",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::SCATTER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_token_ks(makeRoutingTensor(5, hipdnn_frontend::DataType::FLOAT));
             attrs.set_top_k(2);
         },
         routingOf(MoeGroupedMatmulMode::SCATTER,
                   true,
                   true,
                   2,
                   DataType::INT32,
                   DataType::INT32,
                   DataType::FLOAT),
         false,
         false},
        {"ScatterWithoutTokenKs",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::SCATTER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_top_k(2);
         },
         routingOf(MoeGroupedMatmulMode::SCATTER, true, false, 2),
         false,
         false},
        {"ScatterWithZeroTopK",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::SCATTER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_token_ks(makeRoutingTensor(5));
         },
         routingOf(MoeGroupedMatmulMode::SCATTER, true, true, 0),
         false,
         false},
        {"ScatterWithTopKAboveExpertCount",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::SCATTER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_token_ks(makeRoutingTensor(5));
             attrs.set_top_k(3);
         },
         routingOf(MoeGroupedMatmulMode::SCATTER, true, true, 3),
         false,
         false},
        {"FloatFirstTokenOffset",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::NONE);
             attrs.get_first_token_offset()->set_data_type(hipdnn_frontend::DataType::FLOAT);
         },
         routingOf(MoeGroupedMatmulMode::NONE, false, false, 0, DataType::FLOAT),
         false,
         false},
        // Intentional divergence 1: NONE mode carrying a token_index -- the node
        // accepts (the packer canonicalizes the stray tensor away before a
        // descriptor exists), the shared contract rejects (a hand-built
        // FlatBuffers graph can still express it).
        {"NoneCarryingTokenIndex",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::NONE);
             attrs.set_token_index(makeRoutingTensor(4));
         },
         routingOf(MoeGroupedMatmulMode::NONE, true, false, 0),
         true,
         false},
        // Intentional divergence 2: GATHER mode with top_k == 1 -- the node
        // accepts (top_k is meaningless for GATHER and the packer drops it), the
        // shared contract rejects (GATHER requires top_k == 0).
        {"GatherWithTopKOne",
         [](auto& attrs) {
             attrs.set_mode(FrontendMode::GATHER);
             attrs.set_token_index(makeRoutingTensor(4));
             attrs.set_top_k(1);
         },
         routingOf(MoeGroupedMatmulMode::GATHER, true, false, 1),
         true,
         false},
    };

    const hipdnn_frontend::graph::GraphAttributes graphAttrs{};
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);

        auto attrs = validFrontendAttributes();
        testCase.configure(attrs);
        const hipdnn_frontend::graph::MoeGroupedMatmulNode node(std::move(attrs), graphAttrs);
        EXPECT_EQ(node.pre_validate_node().is_good(), testCase.nodeAccepts);

        EXPECT_EQ(checkMoeGroupedMatmulRouting(testCase.routing) == nullptr,
                  testCase.contractAccepts);
    }
}
