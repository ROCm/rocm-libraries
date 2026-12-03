// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Data types of the four batchnorm operations (inference, inference with variance, training,
// backward) on the CPU and GPU reference executors.
//
//   TestGpuBatchnormDataTypeParity          no device: both executors accept a graph exactly when
//                                           the shared rule (reference_rules/BatchnormRules.hpp)
//                                           does
//   TestGpuBatchnormDataTypeAgreementDevice one graph run on both executors from the same random
//                                           inputs; every output compared within a tolerance that
//                                           follows the coarsest type involved

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <set>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"
#include "ScalarTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using namespace hipdnn_test_sdk::utilities::reference_rules;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::TensorLayout;

namespace
{

constexpr DataType UNSET = DataType::UNSET;
constexpr DataType FLOAT = DataType::FLOAT;
constexpr DataType HALF = DataType::HALF;
constexpr DataType BFLOAT = DataType::BFLOAT16;
constexpr DataType DOUBLE = DataType::DOUBLE;
constexpr DataType E4M3 = DataType::FP8_E4M3;
constexpr DataType E5M2 = DataType::FP8_E5M2;

struct Shape
{
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    std::vector<int64_t> channelDims;
    std::vector<int64_t> channelStrides;
};

Shape makeShape(const std::vector<int64_t>& dims, const TensorLayout& layout)
{
    Shape shape;
    shape.dims = dims;
    shape.strides = generateStrides(dims, layout.strideOrder);
    shape.channelDims = {1, dims[1], 1, 1};
    shape.channelStrides = generateStrides(shape.channelDims, layout.strideOrder);
    return shape;
}

using TensorList = std::vector<flatbuffers::Offset<TensorAttributes>>;

void addIo(flatbuffers::FlatBufferBuilder& builder,
           TensorList& tensors,
           const Shape& shape,
           int64_t uid,
           const char* name,
           DataType type)
{
    tensors.push_back(
        CreateTensorAttributesDirect(builder, uid, name, type, &shape.strides, &shape.dims));
}

void addChannel(flatbuffers::FlatBufferBuilder& builder,
                TensorList& tensors,
                const Shape& shape,
                int64_t uid,
                const char* name,
                DataType type)
{
    tensors.push_back(CreateTensorAttributesDirect(
        builder, uid, name, type, &shape.channelStrides, &shape.channelDims));
}

flatbuffers::FlatBufferBuilder finishGraph(flatbuffers::FlatBufferBuilder builder,
                                           TensorList& tensors,
                                           NodeAttributes attributesType,
                                           flatbuffers::Offset<void> attributes,
                                           DataType compute,
                                           DataType ioType)
{
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder, "batchnorm", compute, attributesType, attributes));
    builder.Finish(CreateGraphDirect(
        builder, "batchnorm_data_types", compute, ioType, ioType, &tensors, &nodes));
    return builder;
}

// uids: x 1, mean 2, inv_variance 3, scale 4, bias 5, y 6
constexpr int64_t INF_MEAN = 2;
constexpr int64_t INF_INV_VARIANCE = 3;
constexpr int64_t INF_Y = 6;

flatbuffers::FlatBufferBuilder inferenceGraph(DataType x,
                                              DataType scaleBias,
                                              DataType meanVariance,
                                              DataType y,
                                              DataType compute,
                                              const Shape& shape)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, shape, 1, "x", x);
    addChannel(builder, tensors, shape, INF_MEAN, "mean", meanVariance);
    addChannel(builder, tensors, shape, INF_INV_VARIANCE, "inv_variance", meanVariance);
    addChannel(builder, tensors, shape, 4, "scale", scaleBias);
    addChannel(builder, tensors, shape, 5, "bias", scaleBias);
    addIo(builder, tensors, shape, INF_Y, "y", y);
    const auto attributes = CreateBatchnormInferenceAttributes(builder, 1, 2, 3, 4, 5, 6);
    return finishGraph(std::move(builder),
                       tensors,
                       NodeAttributes::BatchnormInferenceAttributes,
                       attributes.Union(),
                       compute,
                       x);
}

// uids: x 1, mean 2, variance 3, scale 4, bias 5, y 6, epsilon 7 (a baked FLOAT scalar)
constexpr int64_t VAR_VARIANCE = 3;
constexpr int64_t VAR_Y = 6;

flatbuffers::FlatBufferBuilder inferenceVarianceGraph(DataType x,
                                                      DataType scaleBias,
                                                      DataType meanVariance,
                                                      DataType y,
                                                      DataType compute,
                                                      const Shape& shape)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, shape, 1, "x", x);
    addChannel(builder, tensors, shape, 2, "mean", meanVariance);
    addChannel(builder, tensors, shape, VAR_VARIANCE, "variance", meanVariance);
    addChannel(builder, tensors, shape, 4, "scale", scaleBias);
    addChannel(builder, tensors, shape, 5, "bias", scaleBias);
    addIo(builder, tensors, shape, VAR_Y, "y", y);
    tensors.push_back(createScalarTensorAttributes(builder, 7, 1.0e-5, FLOAT, "epsilon"));
    const auto attributes
        = CreateBatchnormInferenceAttributesVarianceExt(builder, 1, 2, 3, 4, 5, 6, 7);
    return finishGraph(std::move(builder),
                       tensors,
                       NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                       attributes.Union(),
                       compute,
                       x);
}

// uids: x 1, scale 2, bias 3, epsilon 4 and momentum 6 (baked FLOAT scalars), y 5, and, when the
// statistics are present, mean 7, inv_variance 8, prev running mean 9, prev running variance 10,
// next running mean 11, next running variance 12
constexpr int64_t TRAIN_Y = 5;
constexpr int64_t TRAIN_MEAN = 7;
constexpr int64_t TRAIN_INV_VARIANCE = 8;
constexpr int64_t TRAIN_PREV_VARIANCE = 10;
constexpr int64_t TRAIN_NEXT_MEAN = 11;
constexpr int64_t TRAIN_NEXT_VARIANCE = 12;

flatbuffers::FlatBufferBuilder trainGraph(DataType x,
                                          DataType scaleBias,
                                          DataType statistics,
                                          DataType y,
                                          DataType compute,
                                          const Shape& shape,
                                          bool withStatistics)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, shape, 1, "x", x);
    addChannel(builder, tensors, shape, 2, "scale", scaleBias);
    addChannel(builder, tensors, shape, 3, "bias", scaleBias);
    tensors.push_back(createScalarTensorAttributes(builder, 4, 1.0e-5, FLOAT, "epsilon"));
    addIo(builder, tensors, shape, TRAIN_Y, "y", y);
    tensors.push_back(createScalarTensorAttributes(builder, 6, 0.1, FLOAT, "momentum"));
    flatbuffers::Optional<int64_t> mean = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVariance = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevMean = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevVariance = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextMean = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextVariance = flatbuffers::nullopt;
    if(withStatistics)
    {
        addChannel(builder, tensors, shape, TRAIN_MEAN, "mean", statistics);
        addChannel(builder, tensors, shape, TRAIN_INV_VARIANCE, "inv_variance", statistics);
        addChannel(builder, tensors, shape, 9, "prev_running_mean", statistics);
        addChannel(
            builder, tensors, shape, TRAIN_PREV_VARIANCE, "prev_running_variance", statistics);
        addChannel(builder, tensors, shape, TRAIN_NEXT_MEAN, "next_running_mean", statistics);
        addChannel(
            builder, tensors, shape, TRAIN_NEXT_VARIANCE, "next_running_variance", statistics);
        mean = TRAIN_MEAN;
        invVariance = TRAIN_INV_VARIANCE;
        prevMean = 9;
        prevVariance = TRAIN_PREV_VARIANCE;
        nextMean = TRAIN_NEXT_MEAN;
        nextVariance = TRAIN_NEXT_VARIANCE;
    }
    const auto attributes = CreateBatchnormAttributes(builder,
                                                      1,
                                                      2,
                                                      3,
                                                      4,
                                                      0,
                                                      prevMean,
                                                      prevVariance,
                                                      6,
                                                      TRAIN_Y,
                                                      mean,
                                                      invVariance,
                                                      nextMean,
                                                      nextVariance);
    return finishGraph(std::move(builder),
                       tensors,
                       NodeAttributes::BatchnormAttributes,
                       attributes.Union(),
                       compute,
                       x);
}

// uids: dy 1, x 2, scale 3, dx 4, dscale 5, dbias 6 and, when the statistics are present, mean 7
// and inv_variance 8
constexpr int64_t BWD_DY = 1;
constexpr int64_t BWD_DX = 4;
constexpr int64_t BWD_DSCALE = 5;
constexpr int64_t BWD_DBIAS = 6;
constexpr int64_t BWD_MEAN = 7;
constexpr int64_t BWD_INV_VARIANCE = 8;

flatbuffers::FlatBufferBuilder backwardGraph(DataType dy,
                                             DataType x,
                                             DataType scaleBias,
                                             DataType meanVariance,
                                             DataType dx,
                                             DataType compute,
                                             const Shape& shape,
                                             bool withStatistics)
{
    flatbuffers::FlatBufferBuilder builder;
    TensorList tensors;
    addIo(builder, tensors, shape, BWD_DY, "dy", dy);
    addIo(builder, tensors, shape, 2, "x", x);
    addChannel(builder, tensors, shape, 3, "scale", scaleBias);
    addIo(builder, tensors, shape, BWD_DX, "dx", dx);
    addChannel(builder, tensors, shape, BWD_DSCALE, "dscale", scaleBias);
    addChannel(builder, tensors, shape, BWD_DBIAS, "dbias", scaleBias);
    flatbuffers::Optional<int64_t> mean = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVariance = flatbuffers::nullopt;
    if(withStatistics)
    {
        addChannel(builder, tensors, shape, BWD_MEAN, "mean", meanVariance);
        addChannel(builder, tensors, shape, BWD_INV_VARIANCE, "inv_variance", meanVariance);
        mean = BWD_MEAN;
        invVariance = BWD_INV_VARIANCE;
    }
    const auto attributes
        = CreateBatchnormBackwardAttributes(builder, 1, 2, mean, invVariance, 3, 0, 4, 5, 6);
    return finishGraph(std::move(builder),
                       tensors,
                       NodeAttributes::BatchnormBackwardAttributes,
                       attributes.Union(),
                       compute,
                       x);
}

// ---------------------------------------------------------------------------------------------
// Rule probes: the types each role is probed with. One role per tie group (the scale and bias of
// the builders share a type, as do the statistics), so a probe of five or six roles stays in the
// thousands of combinations.
// ---------------------------------------------------------------------------------------------

const std::vector<DataType> DATA_PROBE = {FLOAT, HALF, BFLOAT, E5M2, DOUBLE, DataType::INT8};
const std::vector<DataType> SMALL_DATA_PROBE = {FLOAT, BFLOAT, E4M3, DataType::INT8};
const std::vector<DataType> PARAMETER_PROBE = {FLOAT, HALF, BFLOAT, DOUBLE, DataType::INT8};
const std::vector<DataType> COMPUTE_PROBE = {FLOAT, DOUBLE, HALF, BFLOAT, DataType::INT32};

const Shape PROBE_SHAPE = makeShape({2, 3, 4, 4}, TensorLayout::NCHW);

} // namespace

// ---------------------------------------------------------------------------------------------
// No device: both executors accept a graph exactly when the shared rule does
// ---------------------------------------------------------------------------------------------

// The graph builders reject nothing: a combination the rule declines is still a well-formed graph.
TEST(TestGpuBatchnormDataTypeParity, InferenceBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {DATA_PROBE, PARAMETER_PROBE, PARAMETER_PROBE, DATA_PROBE, COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return inferenceGraph(c[0], c[1], c[2], c[3], c[4], PROBE_SHAPE);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormInference({c[0], c[1], c[1], c[2], c[2], c[3], c[4]});
        });
    EXPECT_GT(accepted, 0U);
}

TEST(TestGpuBatchnormDataTypeParity, InferenceVarianceBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {DATA_PROBE, PARAMETER_PROBE, PARAMETER_PROBE, DATA_PROBE, COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return inferenceVarianceGraph(c[0], c[1], c[2], c[3], c[4], PROBE_SHAPE);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormInferenceVariance(
                {c[0], c[1], c[1], c[2], c[2], FLOAT, c[3], c[4]});
        });
    EXPECT_GT(accepted, 0U);
}

// Batch and running statistics present: x, scale and bias, the statistics, y, compute.
TEST(TestGpuBatchnormDataTypeParity, TrainBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {DATA_PROBE, PARAMETER_PROBE, PARAMETER_PROBE, DATA_PROBE, COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return trainGraph(c[0], c[1], c[2], c[3], c[4], PROBE_SHAPE, true);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormTrain(
                {c[0], c[1], c[1], FLOAT, c[3], c[2], c[2], FLOAT, c[2], c[2], c[2], c[2], c[4]});
        });
    EXPECT_GT(accepted, 0U);
}

// No statistics: they take the scale's type, so only x, scale and bias, y and compute vary.
TEST(TestGpuBatchnormDataTypeParity, TrainWithoutStatisticsBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {DATA_PROBE, PARAMETER_PROBE, DATA_PROBE, COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return trainGraph(c[0], c[1], UNSET, c[2], c[3], PROBE_SHAPE, false);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormTrain({c[0],
                                          c[1],
                                          c[1],
                                          FLOAT,
                                          c[2],
                                          UNSET,
                                          UNSET,
                                          FLOAT,
                                          UNSET,
                                          UNSET,
                                          UNSET,
                                          UNSET,
                                          c[3]});
        });
    EXPECT_GT(accepted, 0U);
}

// Saved statistics present: dy, x, scale (with dscale and dbias), the statistics, dx, compute.
TEST(TestGpuBatchnormDataTypeParity, BackwardBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {SMALL_DATA_PROBE,
         SMALL_DATA_PROBE,
         PARAMETER_PROBE,
         PARAMETER_PROBE,
         SMALL_DATA_PROBE,
         COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return backwardGraph(c[0], c[1], c[2], c[3], c[4], c[5], PROBE_SHAPE, true);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormBackward({c[0], c[1], c[2], c[3], c[3], c[4], c[2], c[2], c[5]});
        });
    EXPECT_GT(accepted, 0U);
}

// No saved statistics: they take the scale's type.
TEST(TestGpuBatchnormDataTypeParity, BackwardWithoutStatisticsBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {DATA_PROBE, DATA_PROBE, PARAMETER_PROBE, DATA_PROBE, COMPUTE_PROBE},
        [](const TypeCombo& c) {
            return backwardGraph(c[0], c[1], c[2], UNSET, c[3], c[4], PROBE_SHAPE, false);
        },
        [](const TypeCombo& c) {
            return acceptsBatchnormBackward(
                {c[0], c[1], c[2], UNSET, UNSET, c[3], c[2], c[2], c[4]});
        });
    EXPECT_GT(accepted, 0U);
}

// ---------------------------------------------------------------------------------------------
// Device: the two executors agree on every output
// ---------------------------------------------------------------------------------------------

namespace
{

double epsilonOf(DataType type)
{
    switch(type)
    {
    case DataType::DOUBLE:
        return 2.2e-16;
    case DataType::FLOAT:
        return 1.2e-7;
    case DataType::HALF:
        return 9.8e-4;
    case DataType::BFLOAT16:
        return 7.8e-3;
    case DataType::FP8_E4M3:
    case DataType::FP8_E4M3_FNUZ:
        return 0.125;
    case DataType::FP8_E5M2:
    case DataType::FP8_E5M2_FNUZ:
        return 0.25;
    default:
        return 0.0;
    }
}

// The tolerance follows the coarsest output type; a HALF or BFLOAT16 compute type adds its
// rounding error once per operation (the CPU rounds after every operation, the GPU uses native
// arithmetic), so it counts sixteen times.
AgreementOptions optionsFor(std::initializer_list<DataType> outputTypes, DataType compute)
{
    const bool lowPrecisionCompute = compute == HALF || compute == BFLOAT;
    double epsilon = epsilonOf(compute) * (lowPrecisionCompute ? 16.0 : 1.0);
    for(const auto type : outputTypes)
    {
        epsilon = std::max(epsilon, epsilonOf(type));
    }
    AgreementOptions options;
    options.atol = std::max(1e-3, 4.0 * epsilon);
    options.rtol = options.atol;
    return options;
}

// x and y of every combination are the first and fourth entries.
struct InferenceCase
{
    DataType x, scaleBias, meanVariance, y, compute;
    bool channelsLast;
};

std::vector<InferenceCase> inferenceCases()
{
    return {{FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, false},
            {HALF, FLOAT, FLOAT, HALF, FLOAT, true},
            {BFLOAT, HALF, HALF, BFLOAT, FLOAT, false},
            {E4M3, FLOAT, FLOAT, HALF, FLOAT, false},
            {FLOAT, FLOAT, FLOAT, E5M2, FLOAT, true},
            {HALF, HALF, HALF, HALF, HALF, false},
            {BFLOAT, BFLOAT, BFLOAT, BFLOAT, BFLOAT, true},
            {FLOAT, FLOAT, FLOAT, FLOAT, DOUBLE, false},
            {HALF, FLOAT, FLOAT, FLOAT, DOUBLE, true}};
}

Shape agreementShape(bool channelsLast)
{
    return makeShape({2, 3, 4, 4}, channelsLast ? TensorLayout::NHWC : TensorLayout::NCHW);
}

} // namespace

TEST(TestGpuBatchnormDataTypeAgreementDevice, Inference)
{
    for(const auto& c : inferenceCases())
    {
        SCOPED_TRACE(describe({c.x, c.scaleBias, c.meanVariance, c.y, c.compute}));
        auto options = optionsFor({c.y}, c.compute);
        options.inputRanges = {{INF_MEAN, {-0.5, 0.5}}, {INF_INV_VARIANCE, {0.5, 1.5}}};
        expectExecutorsAgree(
            inferenceGraph(
                c.x, c.scaleBias, c.meanVariance, c.y, c.compute, agreementShape(c.channelsLast)),
            {INF_Y},
            options);
    }
}

TEST(TestGpuBatchnormDataTypeAgreementDevice, InferenceVariance)
{
    for(const auto& c : inferenceCases())
    {
        SCOPED_TRACE(describe({c.x, c.scaleBias, c.meanVariance, c.y, c.compute}));
        auto options = optionsFor({c.y}, c.compute);
        options.inputRanges = {{2, {-0.5, 0.5}}, {VAR_VARIANCE, {0.5, 1.5}}};
        expectExecutorsAgree(
            inferenceVarianceGraph(
                c.x, c.scaleBias, c.meanVariance, c.y, c.compute, agreementShape(c.channelsLast)),
            {VAR_Y},
            options);
    }
}

namespace
{

struct TrainCase
{
    DataType x, scaleBias, statistics, y, compute;
    bool channelsLast;
    bool withStatistics;
};

std::vector<TrainCase> trainCases()
{
    return {{FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, false, true},
            {HALF, FLOAT, FLOAT, HALF, FLOAT, true, true},
            {BFLOAT, FLOAT, FLOAT, BFLOAT, FLOAT, false, true},
            {FLOAT, HALF, HALF, FLOAT, FLOAT, true, true},
            {E4M3, FLOAT, FLOAT, FLOAT, FLOAT, false, true},
            {FLOAT, FLOAT, FLOAT, E5M2, FLOAT, true, true},
            {HALF, HALF, HALF, HALF, HALF, false, true},
            {BFLOAT, BFLOAT, BFLOAT, BFLOAT, BFLOAT, true, true},
            {FLOAT, FLOAT, FLOAT, FLOAT, DOUBLE, false, true},
            {HALF, FLOAT, FLOAT, HALF, FLOAT, false, false}};
}

} // namespace

TEST(TestGpuBatchnormDataTypeAgreementDevice, Train)
{
    for(const auto& c : trainCases())
    {
        SCOPED_TRACE(describe({c.x, c.scaleBias, c.statistics, c.y, c.compute}));
        // Few elements per channel, so a HALF or BFLOAT16 sum stays comparable between the CPU's
        // sequential rounding and the GPU's tree reduction.
        const auto shape
            = makeShape({2, 3, 2, 2}, c.channelsLast ? TensorLayout::NHWC : TensorLayout::NCHW);
        auto options = optionsFor({c.y, c.statistics}, c.compute);
        options.inputRanges = {{TRAIN_PREV_VARIANCE, {0.5, 1.5}}};
        std::set<int64_t> outputs = {TRAIN_Y};
        if(c.withStatistics)
        {
            outputs.insert({TRAIN_MEAN, TRAIN_INV_VARIANCE, TRAIN_NEXT_MEAN, TRAIN_NEXT_VARIANCE});
        }
        expectExecutorsAgree(
            trainGraph(c.x, c.scaleBias, c.statistics, c.y, c.compute, shape, c.withStatistics),
            outputs,
            options);
    }
}

namespace
{

struct BackwardCase
{
    DataType dy, x, scaleBias, meanVariance, dx, compute;
    bool channelsLast;
    bool withStatistics;
};

std::vector<BackwardCase> backwardCases()
{
    return {{FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, false, true},
            {HALF, HALF, FLOAT, FLOAT, HALF, FLOAT, true, true},
            {FLOAT, BFLOAT, FLOAT, FLOAT, BFLOAT, FLOAT, false, true},
            {E4M3, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, true, true},
            {FLOAT, FLOAT, HALF, HALF, E5M2, FLOAT, false, true},
            {HALF, HALF, HALF, HALF, HALF, HALF, true, true},
            {BFLOAT, BFLOAT, BFLOAT, BFLOAT, BFLOAT, BFLOAT, false, true},
            {FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, DOUBLE, true, true},
            {FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, false, false},
            {HALF, HALF, FLOAT, FLOAT, HALF, FLOAT, true, false}};
}

} // namespace

TEST(TestGpuBatchnormDataTypeAgreementDevice, Backward)
{
    for(const auto& c : backwardCases())
    {
        SCOPED_TRACE(describe({c.dy, c.x, c.scaleBias, c.meanVariance, c.dx, c.compute}));
        // Few elements per channel, so a HALF or BFLOAT16 sum stays comparable between the CPU's
        // sequential rounding and the GPU's tree reduction.
        const auto shape
            = makeShape({2, 3, 2, 2}, c.channelsLast ? TensorLayout::NHWC : TensorLayout::NCHW);
        auto options = optionsFor({c.dx, c.scaleBias}, c.compute);
        options.inputRanges
            = {{BWD_DY, {-0.1, 0.1}}, {BWD_MEAN, {-0.5, 0.5}}, {BWD_INV_VARIANCE, {0.5, 1.5}}};
        expectExecutorsAgree(
            backwardGraph(
                c.dy, c.x, c.scaleBias, c.meanVariance, c.dx, c.compute, shape, c.withStatistics),
            {BWD_DX, BWD_DSCALE, BWD_DBIAS},
            options);
    }
}
