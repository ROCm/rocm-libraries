// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>

using namespace hipdnn_test_sdk::utilities::reference_rules;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

namespace
{

constexpr DataType UNSET = DataType::UNSET;
constexpr DataType F = DataType::FLOAT;
constexpr DataType H = DataType::HALF;
constexpr DataType B = DataType::BFLOAT16;
constexpr DataType D = DataType::DOUBLE;

// The families the rules name.
const std::set<DataType>& dataTypes()
{
    static const std::set<DataType> s_types = {DataType::FLOAT,
                                               DataType::HALF,
                                               DataType::BFLOAT16,
                                               DataType::FP8_E4M3,
                                               DataType::FP8_E5M2,
                                               DataType::FP8_E4M3_FNUZ,
                                               DataType::FP8_E5M2_FNUZ};
    return s_types;
}

const std::set<DataType>& parameterTypes()
{
    static const std::set<DataType> s_types = {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16};
    return s_types;
}

const std::set<DataType>& computeTypes()
{
    static const std::set<DataType> s_types
        = {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16};
    return s_types;
}

std::vector<DataType> everyDataType()
{
    std::vector<DataType> types;
    for(const auto type : EnumValuesDataType())
    {
        types.push_back(type);
    }
    return types;
}

const std::vector<int64_t> IO_DIMS = {1, 2, 3, 3};
const std::vector<int64_t> IO_STRIDES = {18, 9, 3, 1};
const std::vector<int64_t> CHANNEL_DIMS = {1, 2, 1, 1};
const std::vector<int64_t> CHANNEL_STRIDES = {2, 1, 1, 1};

using TensorList = std::vector<flatbuffers::Offset<TensorAttributes>>;

void addIo(flatbuffers::FlatBufferBuilder& builder,
           TensorList& tensors,
           int64_t uid,
           const char* name,
           DataType type)
{
    tensors.push_back(
        CreateTensorAttributesDirect(builder, uid, name, type, &IO_STRIDES, &IO_DIMS));
}

void addChannel(flatbuffers::FlatBufferBuilder& builder,
                TensorList& tensors,
                int64_t uid,
                const char* name,
                DataType type)
{
    tensors.push_back(
        CreateTensorAttributesDirect(builder, uid, name, type, &CHANNEL_STRIDES, &CHANNEL_DIMS));
}

flatbuffers::FlatBufferBuilder finish(flatbuffers::FlatBufferBuilder builder,
                                      TensorList& tensors,
                                      NodeAttributes attributesType,
                                      flatbuffers::Offset<void> attributes,
                                      DataType compute)
{
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder, "batchnorm", compute, attributesType, attributes));
    builder.Finish(CreateGraphDirect(builder, "batchnorm_rule", compute, F, F, &tensors, &nodes));
    return builder;
}

flatbuffers::FlatBufferBuilder inferenceGraph(const BatchnormInferenceDataTypes& types)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, 1, "x", types.x);
    addChannel(builder, tensors, 2, "mean", types.mean);
    addChannel(builder, tensors, 3, "inv_variance", types.invVariance);
    addChannel(builder, tensors, 4, "scale", types.scale);
    addChannel(builder, tensors, 5, "bias", types.bias);
    addIo(builder, tensors, 6, "y", types.y);
    const auto attributes = CreateBatchnormInferenceAttributes(builder, 1, 2, 3, 4, 5, 6);
    return finish(std::move(builder),
                  tensors,
                  NodeAttributes::BatchnormInferenceAttributes,
                  attributes.Union(),
                  types.compute);
}

flatbuffers::FlatBufferBuilder inferenceVarianceGraph(const BatchnormInferenceVarianceDataTypes& t)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, 1, "x", t.x);
    addChannel(builder, tensors, 2, "mean", t.mean);
    addChannel(builder, tensors, 3, "variance", t.variance);
    addChannel(builder, tensors, 4, "scale", t.scale);
    addChannel(builder, tensors, 5, "bias", t.bias);
    addIo(builder, tensors, 6, "y", t.y);
    addChannel(builder, tensors, 7, "epsilon", t.epsilon);
    const auto attributes
        = CreateBatchnormInferenceAttributesVarianceExt(builder, 1, 2, 3, 4, 5, 6, 7);
    return finish(std::move(builder),
                  tensors,
                  NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                  attributes.Union(),
                  t.compute);
}

// An optional role whose type is UNSET is left out of the graph.
flatbuffers::FlatBufferBuilder trainGraph(const BatchnormTrainDataTypes& t)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, 1, "x", t.x);
    addChannel(builder, tensors, 2, "scale", t.scale);
    addChannel(builder, tensors, 3, "bias", t.bias);
    addChannel(builder, tensors, 4, "epsilon", t.epsilon);
    addIo(builder, tensors, 5, "y", t.y);
    const auto optionalUid = [&](DataType type, int64_t uid, const char* name) {
        if(type == UNSET)
        {
            return flatbuffers::Optional<int64_t>(flatbuffers::nullopt);
        }
        addChannel(builder, tensors, uid, name, type);
        return flatbuffers::Optional<int64_t>(uid);
    };
    const auto mean = optionalUid(t.mean, 6, "mean");
    const auto invVariance = optionalUid(t.invVariance, 7, "inv_variance");
    const auto momentum = optionalUid(t.momentum, 8, "momentum");
    const auto prevMean = optionalUid(t.prevRunningMean, 9, "prev_running_mean");
    const auto prevVariance = optionalUid(t.prevRunningVariance, 10, "prev_running_variance");
    const auto nextMean = optionalUid(t.nextRunningMean, 11, "next_running_mean");
    const auto nextVariance = optionalUid(t.nextRunningVariance, 12, "next_running_variance");
    const auto attributes = CreateBatchnormAttributes(builder,
                                                      1,
                                                      2,
                                                      3,
                                                      4,
                                                      0,
                                                      prevMean,
                                                      prevVariance,
                                                      momentum,
                                                      5,
                                                      mean,
                                                      invVariance,
                                                      nextMean,
                                                      nextVariance);
    return finish(std::move(builder),
                  tensors,
                  NodeAttributes::BatchnormAttributes,
                  attributes.Union(),
                  t.compute);
}

// mean and invVariance of an UNSET type are left out of the graph.
flatbuffers::FlatBufferBuilder backwardGraph(const BatchnormBackwardDataTypes& t)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, 1, "dy", t.dy);
    addIo(builder, tensors, 2, "x", t.x);
    addChannel(builder, tensors, 3, "scale", t.scale);
    addIo(builder, tensors, 4, "dx", t.dx);
    addChannel(builder, tensors, 5, "dscale", t.dscale);
    addChannel(builder, tensors, 6, "dbias", t.dbias);
    const auto optionalUid = [&](DataType type, int64_t uid, const char* name) {
        if(type == UNSET)
        {
            return flatbuffers::Optional<int64_t>(flatbuffers::nullopt);
        }
        addChannel(builder, tensors, uid, name, type);
        return flatbuffers::Optional<int64_t>(uid);
    };
    const auto mean = optionalUid(t.mean, 7, "mean");
    const auto invVariance = optionalUid(t.invVariance, 8, "inv_variance");
    const auto attributes
        = CreateBatchnormBackwardAttributes(builder, 1, 2, mean, invVariance, 3, 0, 4, 5, 6);
    return finish(std::move(builder),
                  tensors,
                  NodeAttributes::BatchnormBackwardAttributes,
                  attributes.Union(),
                  t.compute);
}

bool operator==(const BatchnormInferenceDataTypes& a, const BatchnormInferenceDataTypes& b)
{
    return a.x == b.x && a.scale == b.scale && a.bias == b.bias && a.mean == b.mean
           && a.invVariance == b.invVariance && a.y == b.y && a.compute == b.compute;
}

bool operator==(const BatchnormBackwardDataTypes& a, const BatchnormBackwardDataTypes& b)
{
    return a.dy == b.dy && a.x == b.x && a.scale == b.scale && a.mean == b.mean
           && a.invVariance == b.invVariance && a.dx == b.dx && a.dscale == b.dscale
           && a.dbias == b.dbias && a.compute == b.compute;
}

const BatchnormInferenceDataTypes ALL_FLOAT_INFERENCE = {F, F, F, F, F, F, F};
const BatchnormInferenceVarianceDataTypes ALL_FLOAT_INFERENCE_VARIANCE = {F, F, F, F, F, F, F, F};
const BatchnormTrainDataTypes ALL_FLOAT_TRAIN
    = {F, F, F, F, F, UNSET, UNSET, UNSET, UNSET, UNSET, UNSET, UNSET, F};
const BatchnormBackwardDataTypes ALL_FLOAT_BACKWARD = {F, F, F, UNSET, UNSET, F, F, F, F};

} // namespace

// ---------------------------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------------------------

TEST(TestBatchnormRules, InferenceAcceptsTheFamiliesPerRole)
{
    for(const auto type : everyDataType())
    {
        SCOPED_TRACE(EnumNameDataType(type));

        auto types = ALL_FLOAT_INFERENCE;
        types.x = type;
        EXPECT_EQ(acceptsBatchnormInference(types), dataTypes().count(type) != 0) << "x";

        types = ALL_FLOAT_INFERENCE;
        types.y = type;
        EXPECT_EQ(acceptsBatchnormInference(types), dataTypes().count(type) != 0) << "y";

        types = ALL_FLOAT_INFERENCE;
        types.scale = type;
        types.bias = type;
        EXPECT_EQ(acceptsBatchnormInference(types), parameterTypes().count(type) != 0)
            << "scale and bias";

        types = ALL_FLOAT_INFERENCE;
        types.mean = type;
        types.invVariance = type;
        EXPECT_EQ(acceptsBatchnormInference(types), parameterTypes().count(type) != 0)
            << "mean and invVariance";

        types = ALL_FLOAT_INFERENCE;
        types.compute = type;
        EXPECT_EQ(acceptsBatchnormInference(types), computeTypes().count(type) != 0) << "compute";
    }
}

TEST(TestBatchnormRules, InferenceTiesScaleToBiasAndMeanToInvVariance)
{
    auto types = ALL_FLOAT_INFERENCE;
    types.scale = H;
    EXPECT_FALSE(acceptsBatchnormInference(types));
    types.bias = H;
    EXPECT_TRUE(acceptsBatchnormInference(types));

    types = ALL_FLOAT_INFERENCE;
    types.mean = B;
    EXPECT_FALSE(acceptsBatchnormInference(types));
    types.invVariance = B;
    EXPECT_TRUE(acceptsBatchnormInference(types));
}

// The combinations either reference accepted before the rule: nothing regresses.
TEST(TestBatchnormRules, InferenceAcceptsEveryCombinationTheReferencesHadRegistered)
{
    // x, scale and bias, mean and inverse variance, y, compute
    const std::array<BatchnormInferenceDataTypes, 9> registered = {{{F, F, F, F, F, F, F},
                                                                    {H, F, F, F, F, H, F},
                                                                    {B, F, F, F, F, B, F},
                                                                    {H, F, F, F, F, F, F},
                                                                    {B, F, F, F, F, F, F},
                                                                    {H, H, H, H, H, H, H},
                                                                    {H, H, H, H, H, H, F},
                                                                    {B, B, B, B, B, B, B},
                                                                    {B, B, B, B, B, B, F}}};
    for(const auto& types : registered)
    {
        EXPECT_TRUE(acceptsBatchnormInference(types)) << types;
    }
}

TEST(TestBatchnormRules, InferenceDataTypesReadsEveryRole)
{
    const BatchnormInferenceDataTypes types
        = {F, H, B, D, DataType::INT8, DataType::FP8_E4M3, DataType::INT32};
    const auto builder = inferenceGraph(types);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(batchnormInferenceDataTypes(graph.getNode(0), graph.getTensorMap()) == types);

    auto withoutScale = graph.getTensorMap();
    withoutScale.erase(4);
    EXPECT_THROW(batchnormInferenceDataTypes(graph.getNode(0), withoutScale),
                 std::invalid_argument);
}

TEST(TestBatchnormRules, InferenceDataTypesRejectsAnotherOperation)
{
    const auto builder = backwardGraph(ALL_FLOAT_BACKWARD);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_THROW(batchnormInferenceDataTypes(graph.getNode(0), graph.getTensorMap()),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// Inference with variance
// ---------------------------------------------------------------------------------------------

TEST(TestBatchnormRules, InferenceVarianceAcceptsTheFamiliesPerRole)
{
    for(const auto type : everyDataType())
    {
        SCOPED_TRACE(EnumNameDataType(type));

        auto types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.x = type;
        EXPECT_EQ(acceptsBatchnormInferenceVariance(types), dataTypes().count(type) != 0) << "x";

        types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.y = type;
        EXPECT_EQ(acceptsBatchnormInferenceVariance(types), dataTypes().count(type) != 0) << "y";

        types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.scale = type;
        types.bias = type;
        EXPECT_EQ(acceptsBatchnormInferenceVariance(types), parameterTypes().count(type) != 0)
            << "scale and bias";

        types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.mean = type;
        types.variance = type;
        EXPECT_EQ(acceptsBatchnormInferenceVariance(types), parameterTypes().count(type) != 0)
            << "mean and variance";

        types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.compute = type;
        EXPECT_EQ(acceptsBatchnormInferenceVariance(types), computeTypes().count(type) != 0)
            << "compute";

        // The epsilon scalar is read as double whatever its type.
        types = ALL_FLOAT_INFERENCE_VARIANCE;
        types.epsilon = type;
        EXPECT_TRUE(acceptsBatchnormInferenceVariance(types)) << "epsilon";
    }
}

TEST(TestBatchnormRules, InferenceVarianceTiesScaleToBiasAndMeanToVariance)
{
    auto types = ALL_FLOAT_INFERENCE_VARIANCE;
    types.bias = H;
    EXPECT_FALSE(acceptsBatchnormInferenceVariance(types));
    types.scale = H;
    EXPECT_TRUE(acceptsBatchnormInferenceVariance(types));

    types = ALL_FLOAT_INFERENCE_VARIANCE;
    types.variance = B;
    EXPECT_FALSE(acceptsBatchnormInferenceVariance(types));
    types.mean = B;
    EXPECT_TRUE(acceptsBatchnormInferenceVariance(types));
}

TEST(TestBatchnormRules, InferenceVarianceAcceptsEveryCombinationTheReferencesHadRegistered)
{
    // x, scale and bias, mean and variance, y, compute; epsilon is a FLOAT scalar
    const std::array<BatchnormInferenceVarianceDataTypes, 9> registered
        = {{{F, F, F, F, F, F, F, F},
            {H, F, F, F, F, F, H, F},
            {B, F, F, F, F, F, B, F},
            {H, F, F, F, F, F, F, F},
            {B, F, F, F, F, F, F, F},
            {H, H, H, H, H, F, H, H},
            {H, H, H, H, H, F, H, F},
            {B, B, B, B, B, F, B, B},
            {B, B, B, B, B, F, B, F}}};
    for(const auto& types : registered)
    {
        EXPECT_TRUE(acceptsBatchnormInferenceVariance(types)) << types;
    }
}

TEST(TestBatchnormRules, InferenceVarianceDataTypesReadsEveryRole)
{
    const BatchnormInferenceVarianceDataTypes types
        = {F, H, B, D, DataType::INT8, DataType::INT32, DataType::FP8_E5M2, DataType::BOOLEAN};
    const auto builder = inferenceVarianceGraph(types);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    const auto read = batchnormInferenceVarianceDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(read.x, types.x);
    EXPECT_EQ(read.scale, types.scale);
    EXPECT_EQ(read.bias, types.bias);
    EXPECT_EQ(read.mean, types.mean);
    EXPECT_EQ(read.variance, types.variance);
    EXPECT_EQ(read.epsilon, types.epsilon);
    EXPECT_EQ(read.y, types.y);
    EXPECT_EQ(read.compute, types.compute);

    auto withoutEpsilon = graph.getTensorMap();
    withoutEpsilon.erase(7);
    EXPECT_THROW(batchnormInferenceVarianceDataTypes(graph.getNode(0), withoutEpsilon),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------------------------

TEST(TestBatchnormRules, TrainAcceptsTheFamiliesPerRole)
{
    for(const auto type : everyDataType())
    {
        SCOPED_TRACE(EnumNameDataType(type));

        auto types = ALL_FLOAT_TRAIN;
        types.x = type;
        EXPECT_EQ(acceptsBatchnormTrain(types), dataTypes().count(type) != 0) << "x";

        types = ALL_FLOAT_TRAIN;
        types.y = type;
        EXPECT_EQ(acceptsBatchnormTrain(types), dataTypes().count(type) != 0) << "y";

        types = ALL_FLOAT_TRAIN;
        types.scale = type;
        types.bias = type;
        EXPECT_EQ(acceptsBatchnormTrain(types), parameterTypes().count(type) != 0)
            << "scale and bias";

        // The statistics of the node, all present, share one type.
        types = ALL_FLOAT_TRAIN;
        types.mean = types.invVariance = types.prevRunningMean = types.prevRunningVariance
            = types.nextRunningMean = types.nextRunningVariance = type;
        // Statistics all UNSET are absent, and resolve to the scale's type.
        EXPECT_EQ(acceptsBatchnormTrain(types), type == UNSET || parameterTypes().count(type) != 0)
            << "statistics";

        types = ALL_FLOAT_TRAIN;
        types.compute = type;
        EXPECT_EQ(acceptsBatchnormTrain(types), computeTypes().count(type) != 0) << "compute";

        // Epsilon and momentum are read as double whatever their type.
        types = ALL_FLOAT_TRAIN;
        types.epsilon = type;
        types.momentum = type;
        EXPECT_TRUE(acceptsBatchnormTrain(types)) << "epsilon and momentum";
    }
}

TEST(TestBatchnormRules, TrainTiesScaleToBiasAndTheStatisticsToOneType)
{
    auto types = ALL_FLOAT_TRAIN;
    types.bias = H;
    EXPECT_FALSE(acceptsBatchnormTrain(types));

    // mean and inverse variance of different types
    types = ALL_FLOAT_TRAIN;
    types.mean = F;
    types.invVariance = H;
    EXPECT_FALSE(acceptsBatchnormTrain(types));

    // a running statistic of another type than the batch statistics
    types = ALL_FLOAT_TRAIN;
    types.mean = F;
    types.invVariance = F;
    types.prevRunningMean = H;
    types.prevRunningVariance = H;
    types.nextRunningMean = H;
    types.nextRunningVariance = H;
    EXPECT_FALSE(acceptsBatchnormTrain(types));

    // one running statistic of another type than the other three
    types = ALL_FLOAT_TRAIN;
    types.prevRunningMean = F;
    types.prevRunningVariance = F;
    types.nextRunningMean = F;
    types.nextRunningVariance = B;
    EXPECT_FALSE(acceptsBatchnormTrain(types));
}

TEST(TestBatchnormRules, TrainStatisticsTypeNeedNotBeTheScaleType)
{
    auto types = ALL_FLOAT_TRAIN;
    types.mean = H;
    types.invVariance = H;
    EXPECT_TRUE(acceptsBatchnormTrain(types));

    // Running statistics alone, without batch statistics
    types = ALL_FLOAT_TRAIN;
    types.prevRunningMean = B;
    types.prevRunningVariance = B;
    types.nextRunningMean = B;
    types.nextRunningVariance = B;
    EXPECT_TRUE(acceptsBatchnormTrain(types));
}

TEST(TestBatchnormRules, TrainResolveGivesAnAbsentStatisticTheTypeOfTheFirstPresentOne)
{
    // No statistics: the scale's type.
    auto types = ALL_FLOAT_TRAIN;
    types.scale = H;
    types.bias = H;
    auto resolved = resolveBatchnormTrainDataTypes(types);
    for(const auto statistic : {resolved.mean,
                                resolved.invVariance,
                                resolved.prevRunningMean,
                                resolved.prevRunningVariance,
                                resolved.nextRunningMean,
                                resolved.nextRunningVariance})
    {
        EXPECT_EQ(statistic, H);
    }

    // Mean present: it gives the type of the others.
    types = ALL_FLOAT_TRAIN;
    types.mean = B;
    resolved = resolveBatchnormTrainDataTypes(types);
    EXPECT_EQ(resolved.invVariance, B);
    EXPECT_EQ(resolved.prevRunningMean, B);
    EXPECT_EQ(resolved.nextRunningVariance, B);

    // Only a running statistic present: it gives the type of the others.
    types = ALL_FLOAT_TRAIN;
    types.nextRunningVariance = H;
    resolved = resolveBatchnormTrainDataTypes(types);
    EXPECT_EQ(resolved.mean, H);
    EXPECT_EQ(resolved.prevRunningMean, H);

    // Resolving changes nothing else, and resolving twice changes nothing more.
    EXPECT_EQ(resolved.x, types.x);
    EXPECT_EQ(resolved.scale, types.scale);
    EXPECT_EQ(resolved.momentum, types.momentum);
    EXPECT_EQ(resolved.compute, types.compute);
    const auto twice = resolveBatchnormTrainDataTypes(resolved);
    EXPECT_EQ(twice.mean, resolved.mean);
    EXPECT_EQ(twice.nextRunningVariance, resolved.nextRunningVariance);
}

TEST(TestBatchnormRules, TrainAcceptsEveryCombinationTheReferencesHadRegistered)
{
    // x, scale and bias, mean and variance, y, compute. The old registrations had every present
    // statistic in the type of the second pair.
    struct Registered
    {
        DataType x, scaleBias, meanVariance, y, compute;
    };
    const std::array<Registered, 7> registered = {{{F, F, F, F, F},
                                                   {H, H, H, H, H},
                                                   {B, B, B, B, B},
                                                   {H, F, F, H, F},
                                                   {B, F, F, B, F},
                                                   {H, F, F, F, F},
                                                   {B, F, F, F, F}}};
    for(const auto& r : registered)
    {
        auto types = ALL_FLOAT_TRAIN;
        types.x = r.x;
        types.scale = r.scaleBias;
        types.bias = r.scaleBias;
        types.y = r.y;
        types.compute = r.compute;

        // statistics absent, batch statistics, running statistics, both
        EXPECT_TRUE(acceptsBatchnormTrain(types)) << types;

        types.mean = r.meanVariance;
        types.invVariance = r.meanVariance;
        EXPECT_TRUE(acceptsBatchnormTrain(types)) << types;

        types.prevRunningMean = r.meanVariance;
        types.prevRunningVariance = r.meanVariance;
        types.nextRunningMean = r.meanVariance;
        types.nextRunningVariance = r.meanVariance;
        EXPECT_TRUE(acceptsBatchnormTrain(types)) << types;
    }
}

TEST(TestBatchnormRules, TrainDataTypesReadsEveryRoleAndLeavesAbsentOnesUnset)
{
    const BatchnormTrainDataTypes everyRole = {F,
                                               H,
                                               B,
                                               D,
                                               DataType::FP8_E4M3,
                                               DataType::INT8,
                                               DataType::INT32,
                                               DataType::BOOLEAN,
                                               DataType::UINT8,
                                               DataType::FP8_E5M2,
                                               DataType::FP8_E4M3_FNUZ,
                                               DataType::FP8_E5M2_FNUZ,
                                               DataType::INT64};
    const auto builder = trainGraph(everyRole);
    GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    auto read = batchnormTrainDataTypes(graph.getNode(0), graph.getTensorMap());
    EXPECT_EQ(read.x, everyRole.x);
    EXPECT_EQ(read.scale, everyRole.scale);
    EXPECT_EQ(read.bias, everyRole.bias);
    EXPECT_EQ(read.epsilon, everyRole.epsilon);
    EXPECT_EQ(read.y, everyRole.y);
    EXPECT_EQ(read.mean, everyRole.mean);
    EXPECT_EQ(read.invVariance, everyRole.invVariance);
    EXPECT_EQ(read.momentum, everyRole.momentum);
    EXPECT_EQ(read.prevRunningMean, everyRole.prevRunningMean);
    EXPECT_EQ(read.prevRunningVariance, everyRole.prevRunningVariance);
    EXPECT_EQ(read.nextRunningMean, everyRole.nextRunningMean);
    EXPECT_EQ(read.nextRunningVariance, everyRole.nextRunningVariance);
    EXPECT_EQ(read.compute, everyRole.compute);

    // Every optional role absent: UNSET.
    const auto bareBuilder = trainGraph(ALL_FLOAT_TRAIN);
    const GraphWrapper bareGraph(bareBuilder.GetBufferPointer(), bareBuilder.GetSize());
    read = batchnormTrainDataTypes(bareGraph.getNode(0), bareGraph.getTensorMap());
    EXPECT_EQ(read.mean, UNSET);
    EXPECT_EQ(read.invVariance, UNSET);
    EXPECT_EQ(read.momentum, UNSET);
    EXPECT_EQ(read.prevRunningMean, UNSET);
    EXPECT_EQ(read.prevRunningVariance, UNSET);
    EXPECT_EQ(read.nextRunningMean, UNSET);
    EXPECT_EQ(read.nextRunningVariance, UNSET);
    EXPECT_EQ(read.x, F);

    // A required tensor, or an optional one the node names, missing from the map.
    auto withoutEpsilon = bareGraph.getTensorMap();
    withoutEpsilon.erase(4);
    EXPECT_THROW(batchnormTrainDataTypes(bareGraph.getNode(0), withoutEpsilon),
                 std::invalid_argument);
    auto withoutMean = graph.getTensorMap();
    withoutMean.erase(6);
    EXPECT_THROW(batchnormTrainDataTypes(graph.getNode(0), withoutMean), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------------------------

TEST(TestBatchnormRules, BackwardAcceptsTheFamiliesPerRole)
{
    for(const auto type : everyDataType())
    {
        SCOPED_TRACE(EnumNameDataType(type));

        auto types = ALL_FLOAT_BACKWARD;
        types.dy = type;
        EXPECT_EQ(acceptsBatchnormBackward(types), dataTypes().count(type) != 0) << "dy";

        types = ALL_FLOAT_BACKWARD;
        types.x = type;
        EXPECT_EQ(acceptsBatchnormBackward(types), dataTypes().count(type) != 0) << "x";

        types = ALL_FLOAT_BACKWARD;
        types.dx = type;
        EXPECT_EQ(acceptsBatchnormBackward(types), dataTypes().count(type) != 0) << "dx";

        types = ALL_FLOAT_BACKWARD;
        types.scale = type;
        types.dscale = type;
        types.dbias = type;
        EXPECT_EQ(acceptsBatchnormBackward(types), parameterTypes().count(type) != 0)
            << "scale, dscale and dbias";

        types = ALL_FLOAT_BACKWARD;
        types.mean = type;
        types.invVariance = type;
        EXPECT_EQ(acceptsBatchnormBackward(types),
                  type == UNSET || parameterTypes().count(type) != 0)
            << "saved statistics";

        types = ALL_FLOAT_BACKWARD;
        types.compute = type;
        EXPECT_EQ(acceptsBatchnormBackward(types), computeTypes().count(type) != 0) << "compute";
    }
}

TEST(TestBatchnormRules, BackwardTiesScaleDscaleDbiasAndTheSavedStatistics)
{
    auto types = ALL_FLOAT_BACKWARD;
    types.dscale = H;
    EXPECT_FALSE(acceptsBatchnormBackward(types));
    types.dbias = H;
    EXPECT_FALSE(acceptsBatchnormBackward(types));
    types.scale = H;
    EXPECT_TRUE(acceptsBatchnormBackward(types));

    types = ALL_FLOAT_BACKWARD;
    types.mean = H;
    types.invVariance = B;
    EXPECT_FALSE(acceptsBatchnormBackward(types));
    types.invVariance = H;
    EXPECT_TRUE(acceptsBatchnormBackward(types));
}

TEST(TestBatchnormRules, BackwardResolveGivesAbsentStatisticsTheTypeOfTheOtherOrTheScale)
{
    auto types = ALL_FLOAT_BACKWARD;
    types.scale = H;
    types.dscale = H;
    types.dbias = H;
    auto resolved = resolveBatchnormBackwardDataTypes(types);
    EXPECT_EQ(resolved.mean, H);
    EXPECT_EQ(resolved.invVariance, H);

    types = ALL_FLOAT_BACKWARD;
    types.mean = B;
    resolved = resolveBatchnormBackwardDataTypes(types);
    EXPECT_EQ(resolved.mean, B);
    EXPECT_EQ(resolved.invVariance, B);

    types = ALL_FLOAT_BACKWARD;
    types.invVariance = H;
    resolved = resolveBatchnormBackwardDataTypes(types);
    EXPECT_EQ(resolved.mean, H);

    // Idempotent, and no other role changes.
    const auto twice = resolveBatchnormBackwardDataTypes(resolved);
    EXPECT_TRUE(twice == resolved);
    EXPECT_EQ(resolved.dy, types.dy);
    EXPECT_EQ(resolved.compute, types.compute);
}

TEST(TestBatchnormRules, BackwardAcceptsEveryCombinationTheReferencesHadRegistered)
{
    // dy, x, scale and bias, mean and inverse variance, dx, compute
    struct Registered
    {
        DataType dy, x, scaleBias, meanVariance, dx, compute;
    };
    const std::array<Registered, 9> registered = {{{F, F, F, F, F, F},
                                                   {H, H, F, F, H, F},
                                                   {B, B, F, F, B, F},
                                                   {H, H, H, H, H, H},
                                                   {B, B, B, B, B, B},
                                                   {H, H, F, F, F, F},
                                                   {B, B, F, F, F, F},
                                                   {F, B, F, F, B, F},
                                                   {F, H, F, F, H, F}}};
    for(const auto& r : registered)
    {
        const BatchnormBackwardDataTypes withStatistics = {r.dy,
                                                           r.x,
                                                           r.scaleBias,
                                                           r.meanVariance,
                                                           r.meanVariance,
                                                           r.dx,
                                                           r.scaleBias,
                                                           r.scaleBias,
                                                           r.compute};
        EXPECT_TRUE(acceptsBatchnormBackward(withStatistics)) << withStatistics;

        auto withoutStatistics = withStatistics;
        withoutStatistics.mean = UNSET;
        withoutStatistics.invVariance = UNSET;
        EXPECT_TRUE(acceptsBatchnormBackward(withoutStatistics)) << withoutStatistics;
    }
}

TEST(TestBatchnormRules, BackwardDataTypesReadsEveryRoleAndLeavesAbsentOnesUnset)
{
    const BatchnormBackwardDataTypes everyRole = {F,
                                                  H,
                                                  B,
                                                  D,
                                                  DataType::INT8,
                                                  DataType::FP8_E4M3,
                                                  DataType::INT32,
                                                  DataType::BOOLEAN,
                                                  DataType::FP8_E5M2};
    auto builder = backwardGraph(everyRole);
    GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(batchnormBackwardDataTypes(graph.getNode(0), graph.getTensorMap()) == everyRole);

    auto withoutDscale = graph.getTensorMap();
    withoutDscale.erase(5);
    EXPECT_THROW(batchnormBackwardDataTypes(graph.getNode(0), withoutDscale),
                 std::invalid_argument);

    builder = backwardGraph(ALL_FLOAT_BACKWARD);
    const GraphWrapper bareGraph(builder.GetBufferPointer(), builder.GetSize());
    const auto read = batchnormBackwardDataTypes(bareGraph.getNode(0), bareGraph.getTensorMap());
    EXPECT_EQ(read.mean, UNSET);
    EXPECT_EQ(read.invVariance, UNSET);
    EXPECT_EQ(read.dy, F);
}
