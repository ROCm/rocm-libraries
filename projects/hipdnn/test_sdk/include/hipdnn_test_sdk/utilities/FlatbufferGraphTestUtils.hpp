// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/moe_grouped_matmul_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/moe_grouped_matmul_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/reduction_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>

namespace hipdnn_test_sdk::utilities
{

inline flatbuffers::FlatBufferBuilder createEmptyValidGraph()
{
    const std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;
    const std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    flatbuffers::FlatBufferBuilder builder;
    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

/// Unpacks a serialized graph, applies `mutate(GraphT&)`, and re-serializes the result.
template <typename Mutate>
flatbuffers::FlatBufferBuilder mutateGraph(const flatbuffers::FlatBufferBuilder& source,
                                           Mutate&& mutate)
{
    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(source.GetBufferPointer());
    mutate(*graph);
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, graph.get()));
    return builder;
}

/// Re-serializes a graph with its first non-virtual tensor marked ragged. The
/// applicability check keys on ragged_offset_tensor_uid being set, so we point it
/// at another existing tensor uid to keep the value plausible. Throws if the graph
/// has no non-virtual tensor to mark.
inline flatbuffers::FlatBufferBuilder makeGraphWithRaggedTensor(const void* serializedGraph)
{
    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(serializedGraph);

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT* target = nullptr;
    for(const auto& tensor : graph->tensors)
    {
        if(!tensor->virtual_)
        {
            target = tensor.get();
            break;
        }
    }
    if(target == nullptr)
    {
        throw std::runtime_error(
            "makeGraphWithRaggedTensor: graph has no non-virtual tensor to mark ragged");
    }
    target->ragged_offset_tensor_uid = graph->tensors.back()->uid;

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, graph.get()));
    return builder;
}

/// Builder-consuming overload mirroring sdpa::withRaggedTensors, so a freshly built
/// graph can be marked ragged inline: makeGraphWithRaggedTensor(createValidMatmulGraph()).
inline flatbuffers::FlatBufferBuilder
    makeGraphWithRaggedTensor(flatbuffers::FlatBufferBuilder&& builder)
{
    return makeGraphWithRaggedTensor(builder.GetBufferPointer());
}

/// Re-serializes a graph with its first non-virtual device tensor (not pass-by-value or
/// constant) given the requested alignment. Throws if the graph has no such tensor.
inline flatbuffers::FlatBufferBuilder makeGraphWithTensorAlignment(const void* serializedGraph,
                                                                   int64_t alignment)
{
    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(serializedGraph);

    const auto target = std::find_if(
        graph->tensors.begin(), graph->tensors.end(), [](const auto& tensor) {
            return !tensor->virtual_ && !tensor->is_runtime_pass_by_value
                   && tensor->value.type == hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE;
        });
    if(target == graph->tensors.end())
    {
        throw std::runtime_error(
            "makeGraphWithTensorAlignment: graph has no non-virtual device tensor to realign");
    }
    (*target)->alignment = alignment;

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, graph.get()));
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    makeGraphWithTensorAlignment(flatbuffers::FlatBufferBuilder&& builder, int64_t alignment)
{
    return makeGraphWithTensorAlignment(builder.GetBufferPointer(), alignment);
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormInferenceGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {1, 3, 224, 224},
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        5,
        "est_mean",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "est_variance",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    const auto bnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributes(
            builder,
            1, // x uid
            5, // mean uid
            6, // inv_variance uid
            3, // scale uid
            4, // bias uid
            2 // y uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes,
        bnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormWithVarianceInferenceGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {1, 3, 224, 224},
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        5,
        "est_mean",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "variance",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value)
    const std::vector<int64_t> passByValueDims = {1};
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        7,
        "epsilon",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &passByValueDims,
        &passByValueDims,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    const auto bnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributesVarianceExt(
            builder,
            1, // x uid
            5, // mean uid
            6, // variance uid
            3, // scale uid
            4, // bias uid
            2, // y uid
            7 // epsilon uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnormWithVariance",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::
            BatchnormInferenceAttributesVarianceExt,
        bnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormWithVarianceInferenceActivGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {1, 3, 224, 224},
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    int64_t uid = 1;

    const auto xUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, xUid, "x", inputDataType, &strides, &dims));

    const auto yBnUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, yBnUid, "y_bn", inputDataType, &strides, &dims, true)); // virtual

    const auto scaleUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        scaleUid,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    const auto biasUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        biasUid,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    const auto meanUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        meanUid,
        "est_mean",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    const auto varUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        varUid,
        "variance",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value)
    const std::vector<int64_t> passByValueDims = {1};
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    const auto epsUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        epsUid,
        "epsilon",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &passByValueDims,
        &passByValueDims,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    const auto yUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, yUid, "y", inputDataType, &strides, &dims));

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    const auto bnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributesVarianceExt(
            builder,
            xUid,
            meanUid,
            varUid,
            scaleUid,
            biasUid,
            yBnUid, // Virtual output
            epsUid);

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnormWithVariance",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::
            BatchnormInferenceAttributesVarianceExt,
        bnormAttributes.Union()));

    const auto activAttributes = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
        builder,
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
        flatbuffers::nullopt, // relu_lower_clip
        flatbuffers::nullopt, // relu_upper_clip
        flatbuffers::nullopt, // relu_lower_clip_slope
        flatbuffers::nullopt, // axis_tensor_uid
        yBnUid, // in_0_tensor_uid (virtual)
        flatbuffers::nullopt, // in_1_tensor_uid
        flatbuffers::nullopt, // in_2_tensor_uid
        yUid); // out_0_tensor_uid

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "activation",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        activAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidBatchnormBwdGraph(const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
                                 const std::vector<int64_t>& dims = {1, 3, 224, 224},
                                 bool hasOptionalAttributes = true,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType scaleBiasDataType
                                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType meanVarianceDataType
                                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                 const std::vector<int64_t>& peerStatsTensorUids = {},
                                 int64_t omittedTensorUid = 0)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    if(omittedTensorUid != 1)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 1, "x", inputDataType, &strides, &dims));
    }

    if(omittedTensorUid != 2)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 2, "dy", inputDataType, &strides, &dims));
    }

    if(omittedTensorUid != 3)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 3, "dx", inputDataType, &strides, &dims));
    }

    if(omittedTensorUid != 4)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 4, "scale", scaleBiasDataType, &derivedStrides, &derivedDims));
    }

    if(omittedTensorUid != 5)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 5, "dscale", scaleBiasDataType, &derivedStrides, &derivedDims));
    }

    if(omittedTensorUid != 6)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 6, "dbias", scaleBiasDataType, &derivedStrides, &derivedDims));
    }

    if(hasOptionalAttributes)
    {
        if(omittedTensorUid != 7)
        {
            tensorAttributes.push_back(
                hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                    builder, 7, "mean", meanVarianceDataType, &derivedStrides, &derivedDims));
        }

        if(omittedTensorUid != 8)
        {
            tensorAttributes.push_back(
                hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                    builder,
                    8,
                    "inv_variance",
                    meanVarianceDataType,
                    &derivedStrides,
                    &derivedDims));
        }
    }

    const auto peerStatsOffset = peerStatsTensorUids.empty()
                                     ? flatbuffers::Offset<flatbuffers::Vector<int64_t>>()
                                     : builder.CreateVector(peerStatsTensorUids);
    const auto bnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormBackwardAttributes(
            builder,
            2, // dy_tensor_uid
            1, // x_tensor_uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(7)
                                  : flatbuffers::nullopt, // mean_tensor_uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(8)
                                  : flatbuffers::nullopt, // inv_variance_tensor_uid
            4, // scale_tensor_uid
            peerStatsOffset, // peer_stats_tensor_uid
            3, // dx_tensor_uid
            5, // dscale_tensor_uid
            6 // dbias_tensor_uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_bwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormBackwardAttributes,
        bnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormFwdInferActGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {1, 3, 224, 224},
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType intermediateDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // inputs
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "scale", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "bias", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 4, "mean", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 5, "inv_variance", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 6, "y", inputDataType, &strides, &dims, true));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 7, "Dy", inputDataType, &strides, &dims, false)); // is_virtual = true

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: Batchnorm Inference
    const auto bnInfAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributes(
            builder,
            1, // x_tensor_uid
            4, // mean_tensor_uid
            5, // inv_variance_tensor_uid
            2, // scale_tensor_uid
            3, // bias_tensor_uid
            6 // y_tensor_uid (BN_Y - virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_inference",
        intermediateDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes,
        bnInfAttributes.Union()));

    // Node 1: Pointwise (RELU_FWD)
    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            std::nullopt, // relu_lower_clip
            std::nullopt, // relu_upper_clip
            std::nullopt, // relu_lower_clip_slope
            flatbuffers::nullopt, // axis_tensor_uid
            6, // in_0_tensor_uid (BN_Y)
            flatbuffers::nullopt, // in_1_tensor_uid
            flatbuffers::nullopt, // in_2_tensor_uid
            7 // out_0_tensor_uid (Dy - not virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "relu_fwd",
        intermediateDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormInferActBwdGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {1, 3, 224, 224},
    bool hasOptionalAttributes = true,
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType intermediateDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // inputs
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "scale", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "bias", intermediateDataType, &derivedStrides, &derivedDims));

    if(hasOptionalAttributes)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 4, "mean", intermediateDataType, &derivedStrides, &derivedDims));

        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 5, "inv_variance", intermediateDataType, &derivedStrides, &derivedDims));
    }

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 6, "dy", inputDataType, &strides, &dims));

    // output tensors
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 7, "dx", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 8, "dscale", intermediateDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 9, "dbias", intermediateDataType, &derivedStrides, &derivedDims));

    // virtual tensors
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 10, "BN_Y", inputDataType, &strides, &dims, true)); // is_virtual = true

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 11, "DX_drelu", inputDataType, &strides, &dims, true)); // is_virtual = true

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: Batchnorm Inference
    const auto bnInfAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributes(
            builder,
            1, // x_tensor_uid
            hasOptionalAttributes ? 4 : 0, // mean_tensor_uid
            hasOptionalAttributes ? 5 : 0, // inv_variance_tensor_uid
            2, // scale_tensor_uid
            3, // bias_tensor_uid
            10 // y_tensor_uid (BN_Y - virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_inference",
        intermediateDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes,
        bnInfAttributes.Union()));

    // Node 1: Pointwise (RELU_BWD)
    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_BWD,
            std::nullopt, // relu_lower_clip
            std::nullopt, // relu_upper_clip
            std::nullopt, // relu_lower_clip_slope
            flatbuffers::nullopt, // axis_tensor_uid
            6, // in_0_tensor_uid (dy)
            flatbuffers::Optional<int64_t>(10), // in_1_tensor_uid (BN_Y)
            flatbuffers::nullopt, // in_2_tensor_uid
            11 // out_0_tensor_uid (DX_drelu - virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "relu_bwd",
        intermediateDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union()));

    // Node 2: Batchnorm Backward
    const auto bnBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormBackwardAttributes(
            builder,
            11, // dy_tensor_uid (DX_drelu)
            1, // x_tensor_uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(4)
                                  : flatbuffers::nullopt, // mean_tensor_uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(5)
                                  : flatbuffers::nullopt, // inv_variance_tensor_uid
            2, // scale_tensor_uid
            flatbuffers::Offset<flatbuffers::Vector<int64_t>>(), // peer_stats_tensor_uid
            7, // dx_tensor_uid
            8, // dscale_tensor_uid
            9 // dbias_tensor_uid
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_backward",
        intermediateDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormBackwardAttributes,
        bnBwdAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidBatchnormFwdTrainingGraph(const std::vector<int64_t>& strides = {588, 196, 14, 1},
                                         const std::vector<int64_t>& dims = {1, 3, 14, 14},
                                         bool withMeanVariance = true,
                                         bool overrideShapeEnabled = false,
                                         bool runtimeEpsilon = false,
                                         bool withRunningStatsAndMomentum = false,
                                         bool runtimeMomentum = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // Required tensors
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &strides, &dims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &strides, &dims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value): baked constant, or a pure runtime PBV scalar with no
    // baked value when runtimeEpsilon is set.
    const std::vector<int64_t> passByValueDims = {1};
    if(runtimeEpsilon)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                5,
                "epsilon",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &passByValueDims,
                &passByValueDims,
                false,
                hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE,
                0,
                true));
    }
    else
    {
        const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                5,
                "epsilon",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &passByValueDims,
                &passByValueDims,
                false,
                hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
                builder.CreateStruct(epsilonVal).Union()));
    }

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;

    if(withMeanVariance)
    {
        // Optional mean/variance output tensors
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                6,
                "mean",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                7,
                "inv_variance",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        meanUid = flatbuffers::Optional<int64_t>(6);
        invVarUid = flatbuffers::Optional<int64_t>(7);
    }

    flatbuffers::Optional<int64_t> prevMeanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevVarianceUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> momentumUid = flatbuffers::nullopt;

    if(withRunningStatsAndMomentum)
    {
        // Optional running-stats inputs: prev mean/variance are always baked data
        // tensors; momentum is pass-by-value, baked unless runtimeMomentum is set.
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                8,
                "prev_running_mean",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                9,
                "prev_running_variance",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));

        if(runtimeMomentum)
        {
            tensorAttributes.push_back(
                hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                    builder,
                    10,
                    "momentum",
                    hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                    &passByValueDims,
                    &passByValueDims,
                    false,
                    hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE,
                    0,
                    true));
        }
        else
        {
            const hipdnn_flatbuffers_sdk::data_objects::Float32Value momentumVal(0.1f);
            tensorAttributes.push_back(
                hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                    builder,
                    10,
                    "momentum",
                    hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                    &passByValueDims,
                    &passByValueDims,
                    false,
                    hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
                    builder.CreateStruct(momentumVal).Union()));
        }

        prevMeanUid = flatbuffers::Optional<int64_t>(8);
        prevVarianceUid = flatbuffers::Optional<int64_t>(9);
        momentumUid = flatbuffers::Optional<int64_t>(10);
    }

    const auto bnormAttributes = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormAttributes(
        builder,
        1, // x_tensor_uid
        3, // scale_tensor_uid
        4, // bias_tensor_uid
        5, // epsilon_tensor_uid
        0, // peer_stats_tensor_uid
        prevMeanUid, // prev_running_mean_tensor_uid
        prevVarianceUid, // prev_running_variance_tensor_uid
        momentumUid, // momentum_tensor_uid
        2, // y_tensor_uid
        meanUid, // mean_tensor_uid
        invVarUid, // inv_variance_tensor_uid
        flatbuffers::nullopt, // next_running_mean_tensor_uid
        flatbuffers::nullopt // next_running_variance_tensor_uid
    );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_training",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormAttributes,
        bnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBatchnormFwdTrainingActivGraph(
    bool withMeanVariance = true,
    bool withRunningStats = false,
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activMode
    = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
    const std::vector<int64_t>& strides = {588, 196, 14, 1},
    const std::vector<int64_t>& dims = {1, 3, 14, 14},
    std::optional<float> reluLowerClipSlope = std::nullopt)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    int64_t uid = 1;

    // Required tensors
    const auto xTensorUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        xTensorUid,
        "x",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims));

    const auto scaleTensorUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        scaleTensorUid,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    const auto biasTensorUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        biasTensorUid,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value)
    const auto epsilonTensorUid = uid++;
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributes(
        builder,
        epsilonTensorUid,
        builder.CreateString("epsilon"),
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        0,
        0,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    // BN output (virtual - intermediate between BN and activation)
    const auto yBnTensorUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        yBnTensorUid,
        "y_bn",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims,
        true)); // virtual

    // Final activation output (non-virtual)
    const auto yTensorUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        yTensorUid,
        "y",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims));

    flatbuffers::Optional<int64_t> meanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> invVarUid = flatbuffers::nullopt;

    if(withMeanVariance)
    {
        const auto meanTensorUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                meanTensorUid,
                "mean",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        meanUid = flatbuffers::Optional<int64_t>(meanTensorUid);

        const auto invVarTensorUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                invVarTensorUid,
                "inv_variance",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        invVarUid = flatbuffers::Optional<int64_t>(invVarTensorUid);
    }

    flatbuffers::Optional<int64_t> prevRunningMeanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> prevRunningVarUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> momentumUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextRunningMeanUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> nextRunningVarUid = flatbuffers::nullopt;

    if(withRunningStats)
    {
        const auto prevMeanUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                prevMeanUid,
                "prev_running_mean",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        prevRunningMeanUid = flatbuffers::Optional<int64_t>(prevMeanUid);

        const auto prevVarUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                prevVarUid,
                "prev_running_variance",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        prevRunningVarUid = flatbuffers::Optional<int64_t>(prevVarUid);

        const auto momUid = uid++;
        const hipdnn_flatbuffers_sdk::data_objects::Float32Value momentumVal(0.1f);
        tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributes(
            builder,
            momUid,
            builder.CreateString("momentum"),
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            0,
            0,
            false,
            hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
            builder.CreateStruct(momentumVal).Union()));
        momentumUid = flatbuffers::Optional<int64_t>(momUid);

        const auto nextMeanUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                nextMeanUid,
                "next_running_mean",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        nextRunningMeanUid = flatbuffers::Optional<int64_t>(nextMeanUid);

        const auto nextVarUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                nextVarUid,
                "next_running_variance",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
        nextRunningVarUid = flatbuffers::Optional<int64_t>(nextVarUid);
    }

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: Batchnorm forward training
    const auto bnormAttributes = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormAttributes(
        builder,
        xTensorUid,
        scaleTensorUid,
        biasTensorUid,
        epsilonTensorUid,
        0, // peer_stats_tensor_uid
        prevRunningMeanUid,
        prevRunningVarUid,
        momentumUid,
        yBnTensorUid, // Virtual output
        meanUid,
        invVarUid,
        nextRunningMeanUid,
        nextRunningVarUid);

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_training",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormAttributes,
        bnormAttributes.Union()));

    // Node 1: Activation
    const auto activAttributes = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
        builder,
        activMode,
        flatbuffers::nullopt, // relu_lower_clip
        flatbuffers::nullopt, // relu_upper_clip
        reluLowerClipSlope, // relu_lower_clip_slope
        flatbuffers::nullopt, // axis_tensor_uid
        yBnTensorUid, // in_0_tensor_uid (virtual)
        flatbuffers::nullopt, // in_1_tensor_uid
        flatbuffers::nullopt, // in_2_tensor_uid
        yTensorUid); // out_0_tensor_uid

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "activation",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        activAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidConvFwdGraph(const std::vector<int64_t>& xDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& xStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& wDims = {4, 4, 1, 1},
                            const std::vector<int64_t>& wStrides = {4, 1, 1, 1},
                            const std::vector<int64_t>& yDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& yStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& convPrePadding = {0, 0},
                            const std::vector<int64_t>& convPostPadding = {0, 0},
                            const std::vector<int64_t>& convStrides = {1, 1},
                            const std::vector<int64_t>& convDilation = {1, 1},
                            hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                            bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", dataType, &xStrides, &xDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "w", dataType, &wStrides, &wDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "y", dataType, &yStrides, &yDims));

    const auto convAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateConvolutionFwdAttributesDirect(
            builder,
            1, // x tensor uid
            2, // w tensor uid
            3, // y tensor uid
            &convPrePadding,
            &convPostPadding,
            &convStrides,
            &convDilation,
            hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "conv_fwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes,
        convAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidConvBwdGraph(const std::vector<int64_t>& dxDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& dxStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& wDims = {4, 4, 1, 1},
                            const std::vector<int64_t>& wStrides = {4, 1, 1, 1},
                            const std::vector<int64_t>& dyDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& dyStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& convPrePadding = {0, 0},
                            const std::vector<int64_t>& convPostPadding = {0, 0},
                            const std::vector<int64_t>& convStrides = {1, 1},
                            const std::vector<int64_t>& convDilation = {1, 1},
                            hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "dy", dataType, &dyStrides, &dyDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "w", dataType, &wStrides, &wDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "dx", dataType, &dxStrides, &dxDims));

    const auto convAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateConvolutionBwdAttributesDirect(
            builder,
            1, // dy tensor uid
            2, // w tensor uid
            3, // dx tensor uid
            &convPrePadding,
            &convPostPadding,
            &convStrides,
            &convDilation,
            hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "conv_bwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes,
        convAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidConvWrwGraph(const std::vector<int64_t>& xDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& xStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& dwDims = {4, 4, 1, 1},
                            const std::vector<int64_t>& dwStrides = {4, 1, 1, 1},
                            const std::vector<int64_t>& dyDims = {4, 4, 4, 4},
                            const std::vector<int64_t>& dyStrides = {64, 16, 4, 1},
                            const std::vector<int64_t>& convPrePadding = {0, 0},
                            const std::vector<int64_t>& convPostPadding = {0, 0},
                            const std::vector<int64_t>& convStrides = {1, 1},
                            const std::vector<int64_t>& convDilation = {1, 1},
                            hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", dataType, &xStrides, &xDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "dy", dataType, &dyStrides, &dyDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "dw", dataType, &dwStrides, &dwDims));

    const auto convAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateConvolutionWrwAttributesDirect(
            builder,
            1, // x tensor uid
            2, // dy tensor uid
            3, // w tensor uid
            &convPrePadding,
            &convPostPadding,
            &convStrides,
            &convDilation,
            hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "conv_wrw",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes,
        convAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// Configuration for a single-node pointwise graph.
struct PointwiseGraphSpec
{
    // Unary pointwise graph: a single input/output, no second or third operand.
    static PointwiseGraphSpec unary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode
                                    = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                                    const std::vector<int64_t>& inputDims = {1, 3, 4, 4},
                                    std::optional<std::vector<int64_t>> inputStrides
                                    = std::vector<int64_t>{48, 16, 4, 1},
                                    const std::vector<int64_t>& outputDims = {1, 3, 4, 4},
                                    std::optional<std::vector<int64_t>> outputStrides
                                    = std::vector<int64_t>{48, 16, 4, 1},
                                    hipdnn_flatbuffers_sdk::data_objects::DataType ioDataType
                                    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                                    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                    std::optional<float> reluLowerClip = std::nullopt,
                                    std::optional<float> reluUpperClip = std::nullopt,
                                    std::optional<float> reluLowerClipSlope = std::nullopt,
                                    std::optional<float> swishBeta = std::nullopt,
                                    std::optional<float> eluAlpha = std::nullopt,
                                    std::optional<float> softplusBeta = std::nullopt,
                                    bool virtualInput = false,
                                    bool virtualOutput = false,
                                    bool overrideShapeEnabled = false)
    {
        PointwiseGraphSpec spec;
        spec.mode = mode;
        spec.inputDims = inputDims;
        spec.inputStrides = std::move(inputStrides);
        spec.outputDims = outputDims;
        spec.outputStrides = std::move(outputStrides);
        spec.ioDataType = ioDataType;
        spec.computeDataType = computeDataType;
        spec.reluLowerClip = reluLowerClip;
        spec.reluUpperClip = reluUpperClip;
        spec.reluLowerClipSlope = reluLowerClipSlope;
        spec.swishBeta = swishBeta;
        spec.eluAlpha = eluAlpha;
        spec.softplusBeta = softplusBeta;
        spec.virtualInput = virtualInput;
        spec.virtualOutput = virtualOutput;
        spec.overrideShapeEnabled = overrideShapeEnabled;
        return spec;
    }

    // Binary pointwise graph: a second input is always present (in_1 uid 3), no third operand.
    static PointwiseGraphSpec binary(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode
        = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD,
        const std::vector<int64_t>& inputDims = {1, 3, 4, 4},
        std::optional<std::vector<int64_t>> inputStrides = std::vector<int64_t>{48, 16, 4, 1},
        const std::vector<int64_t>& outputDims = {1, 3, 4, 4},
        std::optional<std::vector<int64_t>> outputStrides = std::vector<int64_t>{48, 16, 4, 1},
        const std::vector<int64_t>& secondInputDims = {1, 3, 1, 1},
        std::optional<std::vector<int64_t>> secondInputStrides = std::vector<int64_t>{3, 1, 1, 1},
        hipdnn_flatbuffers_sdk::data_objects::DataType ioDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> secondInputDataType
        = std::nullopt,
        bool virtualInput = false,
        bool virtualOutput = false,
        bool virtualSecondInput = false,
        bool overrideShapeEnabled = false)
    {
        PointwiseGraphSpec spec;
        spec.mode = mode;
        spec.inputDims = inputDims;
        spec.inputStrides = std::move(inputStrides);
        spec.outputDims = outputDims;
        spec.outputStrides = std::move(outputStrides);
        spec.secondInputDims = secondInputDims;
        spec.secondInputStrides = std::move(secondInputStrides);
        spec.ioDataType = ioDataType;
        spec.computeDataType = computeDataType;
        spec.secondInputDataType = secondInputDataType;
        spec.virtualInput = virtualInput;
        spec.virtualOutput = virtualOutput;
        spec.virtualSecondInput = virtualSecondInput;
        spec.overrideShapeEnabled = overrideShapeEnabled;
        return spec;
    }

    // Every pointwise field distinct and non-null, for serialization round-trip tests: a field
    // holding its default on both sides of the trip cannot catch a writer/reader bug in it.
    static PointwiseGraphSpec fullyPopulated()
    {
        PointwiseGraphSpec spec;
        spec.mode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::DIV;
        spec.inputDims = {1, 2, 3, 4};
        spec.inputStrides = std::vector<int64_t>{5, 6, 7, 8};
        spec.outputDims = spec.inputDims;
        spec.outputStrides = spec.inputStrides;
        spec.secondInputDims = spec.inputDims;
        spec.secondInputStrides = spec.inputStrides;
        spec.thirdInputDims = spec.inputDims;
        spec.thirdInputStrides = spec.inputStrides;
        spec.axisTensorUid = 0;
        spec.ioDataType = hipdnn_flatbuffers_sdk::data_objects::DataType::UINT8;
        spec.reluLowerClip = 1.f;
        spec.reluUpperClip = 2.f;
        spec.reluLowerClipSlope = 3.f;
        spec.swishBeta = 4.f;
        spec.eluAlpha = 5.f;
        spec.softplusBeta = 6.f;
        return spec;
    }

    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode
        = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD;

    std::vector<int64_t> inputDims{1, 3, 4, 4};
    std::optional<std::vector<int64_t>> inputStrides{std::vector<int64_t>{48, 16, 4, 1}};
    std::vector<int64_t> outputDims{1, 3, 4, 4};
    std::optional<std::vector<int64_t>> outputStrides{std::vector<int64_t>{48, 16, 4, 1}};

    std::optional<std::vector<int64_t>> secondInputDims;
    std::optional<std::vector<int64_t>> secondInputStrides{std::vector<int64_t>{48, 16, 4, 1}};
    std::optional<std::vector<int64_t>> thirdInputDims;
    std::optional<std::vector<int64_t>> thirdInputStrides{std::vector<int64_t>{48, 16, 4, 1}};
    // Emitted as the node's axis_tensor_uid; no tensor is created for it.
    std::optional<int64_t> axisTensorUid;

    hipdnn_flatbuffers_sdk::data_objects::DataType ioDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    // Both default to ioDataType when unset.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> secondInputDataType;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> thirdInputDataType;

    std::optional<float> reluLowerClip;
    std::optional<float> reluUpperClip;
    std::optional<float> reluLowerClipSlope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;

    bool virtualInput = false;
    bool virtualOutput = false;
    bool virtualSecondInput = false;
    bool virtualThirdInput = false;
    bool overrideShapeEnabled = false;
};

// Builds a single-node pointwise graph from `spec`.
inline flatbuffers::FlatBufferBuilder createPointwiseGraph(const PointwiseGraphSpec& spec)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;

    std::vector<::flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;

    const std::vector<int64_t>* inputStridesPtr
        = spec.inputStrides ? &spec.inputStrides.value() : nullptr;
    const std::vector<int64_t>* outputStridesPtr
        = spec.outputStrides ? &spec.outputStrides.value() : nullptr;

    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        builder, 1, "input", spec.ioDataType, inputStridesPtr, &spec.inputDims, spec.virtualInput));

    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(builder,
                                                                          2,
                                                                          "output",
                                                                          spec.ioDataType,
                                                                          outputStridesPtr,
                                                                          &spec.outputDims,
                                                                          spec.virtualOutput));

    flatbuffers::Optional<int64_t> in1Uid = flatbuffers::nullopt;
    if(spec.secondInputDims.has_value())
    {
        const std::vector<int64_t>* secondInputStridesPtr
            = spec.secondInputStrides ? &spec.secondInputStrides.value() : nullptr;
        tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
            builder,
            3,
            "second_input",
            spec.secondInputDataType.value_or(spec.ioDataType),
            secondInputStridesPtr,
            &spec.secondInputDims.value(),
            spec.virtualSecondInput));
        in1Uid = 3;
    }

    flatbuffers::Optional<int64_t> in2Uid = flatbuffers::nullopt;
    if(spec.thirdInputDims.has_value())
    {
        const std::vector<int64_t>* thirdInputStridesPtr
            = spec.thirdInputStrides ? &spec.thirdInputStrides.value() : nullptr;
        tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
            builder,
            4,
            "third_input",
            spec.thirdInputDataType.value_or(spec.ioDataType),
            thirdInputStridesPtr,
            &spec.thirdInputDims.value(),
            spec.virtualThirdInput));
        in2Uid = 4;
    }

    const auto pwAttr = data_objects::CreatePointwiseAttributes(builder,
                                                                spec.mode,
                                                                spec.reluLowerClip,
                                                                spec.reluUpperClip,
                                                                spec.reluLowerClipSlope,
                                                                spec.axisTensorUid,
                                                                1,
                                                                in1Uid,
                                                                in2Uid,
                                                                2,
                                                                spec.swishBeta,
                                                                spec.eluAlpha,
                                                                spec.softplusBeta);

    std::vector<::flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(
        data_objects::CreateNodeDirect(builder,
                                       "pointwise",
                                       spec.computeDataType,
                                       data_objects::NodeAttributes::PointwiseAttributes,
                                       pwAttr.Union()));

    const auto graphOffset = data_objects::CreateGraphDirect(builder,
                                                             "test",
                                                             data_objects::DataType::FLOAT,
                                                             data_objects::DataType::FLOAT,
                                                             data_objects::DataType::FLOAT,
                                                             &tensorAttributes,
                                                             &nodes,
                                                             flatbuffers::nullopt,
                                                             spec.overrideShapeEnabled);
    builder.Finish(graphOffset);

    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidConvFwdBiasActivGraph(const std::vector<int64_t>& xDims,
                                     const std::vector<int64_t>& xStrides,
                                     const std::vector<int64_t>& wDims,
                                     const std::vector<int64_t>& wStrides,
                                     const std::vector<int64_t>& yDims,
                                     const std::vector<int64_t>& yStrides,
                                     const std::vector<int64_t>& convPrePadding,
                                     const std::vector<int64_t>& convPostPadding,
                                     const std::vector<int64_t>& convStrides,
                                     const std::vector<int64_t>& convDilation,
                                     bool doBias,
                                     hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activMode,
                                     std::optional<float> reluLowerClip,
                                     std::optional<float> reluUpperClip,
                                     std::optional<float> reluLowerClipSlope,
                                     std::optional<float> swishBeta,
                                     std::optional<float> eluAlpha,
                                     std::optional<float> softplusBeta,
                                     hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                                     bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;
    int64_t tensorUid = 1;

    const auto xTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, xTensorUid, "x", dataType, &xStrides, &xDims));

    const auto wTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, wTensorUid, "w", dataType, &wStrides, &wDims));

    // Virtual y_conv tensor
    const auto yConvTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, yConvTensorUid, "y_conv", dataType, &yStrides, &yDims, true));

    int64_t biasTensorUid;
    int64_t yBiasTensorUid;
    if(doBias)
    {
        const auto biasDims = hipdnn_data_sdk::utilities::getDerivedShape(yDims);
        const auto biasStrides = hipdnn_data_sdk::utilities::generateStrides(
            biasDims, hipdnn_data_sdk::utilities::extractStrideOrder(yDims));

        biasTensorUid = tensorUid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, biasTensorUid, "bias", dataType, &biasStrides, &biasDims));
        // Virtual y_bias tensor
        yBiasTensorUid = tensorUid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, yBiasTensorUid, "y_bias", dataType, &yStrides, &yDims, true));
    }

    const auto yTensorUid = tensorUid;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, yTensorUid, "y", dataType, &yStrides, &yDims));

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    const auto convAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateConvolutionFwdAttributesDirect(
            builder,
            xTensorUid,
            wTensorUid,
            yConvTensorUid,
            &convPrePadding,
            &convPostPadding,
            &convStrides,
            &convDilation,
            hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION);
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "conv_fwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes,
        convAttributes.Union()));

    if(doBias)
    {
        const auto biasAttributes = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            yConvTensorUid,
            biasTensorUid,
            flatbuffers::nullopt,
            yBiasTensorUid);
        nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
            builder,
            "bias",
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
            biasAttributes.Union()));
    }

    const auto activAttributes = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
        builder,
        activMode,
        reluLowerClip,
        reluUpperClip,
        reluLowerClipSlope,
        flatbuffers::nullopt,
        doBias ? yBiasTensorUid : yConvTensorUid,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        yTensorUid,
        swishBeta,
        eluAlpha,
        softplusBeta);
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "activ",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        activAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidConvFwdActivGraph(const std::vector<int64_t>& xDims = {4, 4, 4, 4},
                                 const std::vector<int64_t>& xStrides = {64, 16, 4, 1},
                                 const std::vector<int64_t>& wDims = {4, 4, 1, 1},
                                 const std::vector<int64_t>& wStrides = {4, 1, 1, 1},
                                 const std::vector<int64_t>& yDims = {4, 4, 4, 4},
                                 const std::vector<int64_t>& yStrides = {64, 16, 4, 1},
                                 const std::vector<int64_t>& convPrePadding = {0, 0},
                                 const std::vector<int64_t>& convPostPadding = {0, 0},
                                 const std::vector<int64_t>& convStrides = {1, 1},
                                 const std::vector<int64_t>& convDilation = {1, 1},
                                 hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activMode
                                 = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                                 std::optional<float> reluLowerClip = std::nullopt,
                                 std::optional<float> reluUpperClip = std::nullopt,
                                 std::optional<float> reluLowerClipSlope = std::nullopt,
                                 std::optional<float> swishBeta = std::nullopt,
                                 std::optional<float> eluAlpha = std::nullopt,
                                 std::optional<float> softplusBeta = std::nullopt,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    return createValidConvFwdBiasActivGraph(xDims,
                                            xStrides,
                                            wDims,
                                            wStrides,
                                            yDims,
                                            yStrides,
                                            convPrePadding,
                                            convPostPadding,
                                            convStrides,
                                            convDilation,
                                            false,
                                            activMode,
                                            reluLowerClip,
                                            reluUpperClip,
                                            reluLowerClipSlope,
                                            swishBeta,
                                            eluAlpha,
                                            softplusBeta,
                                            dataType);
}

inline flatbuffers::FlatBufferBuilder createValidConvFwdBiasActivGraph(
    const std::vector<int64_t>& xDims = {4, 4, 4, 4},
    const std::vector<int64_t>& xStrides = {64, 16, 4, 1},
    const std::vector<int64_t>& wDims = {4, 4, 1, 1},
    const std::vector<int64_t>& wStrides = {4, 1, 1, 1},
    const std::vector<int64_t>& yDims = {4, 4, 4, 4},
    const std::vector<int64_t>& yStrides = {64, 16, 4, 1},
    const std::vector<int64_t>& convPrePadding = {0, 0},
    const std::vector<int64_t>& convPostPadding = {0, 0},
    const std::vector<int64_t>& convStrides = {1, 1},
    const std::vector<int64_t>& convDilation = {1, 1},
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activMode
    = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
    std::optional<float> reluLowerClip = std::nullopt,
    std::optional<float> reluUpperClip = std::nullopt,
    std::optional<float> reluLowerClipSlope = std::nullopt,
    std::optional<float> swishBeta = std::nullopt,
    std::optional<float> eluAlpha = std::nullopt,
    std::optional<float> softplusBeta = std::nullopt,
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    bool overrideShapeEnabled = false)
{
    return createValidConvFwdBiasActivGraph(xDims,
                                            xStrides,
                                            wDims,
                                            wStrides,
                                            yDims,
                                            yStrides,
                                            convPrePadding,
                                            convPostPadding,
                                            convStrides,
                                            convDilation,
                                            true,
                                            activMode,
                                            reluLowerClip,
                                            reluUpperClip,
                                            reluLowerClipSlope,
                                            swishBeta,
                                            eluAlpha,
                                            softplusBeta,
                                            dataType,
                                            overrideShapeEnabled);
}

inline flatbuffers::FlatBufferBuilder
    createValidMatmulGraph(const std::vector<int64_t>& aDims = {4, 8},
                           const std::vector<int64_t>& aStrides = {8, 1},
                           const std::vector<int64_t>& bDims = {8, 5},
                           const std::vector<int64_t>& bStrides = {5, 1},
                           const std::vector<int64_t>& cDims = {4, 5},
                           const std::vector<int64_t>& cStrides = {5, 1},
                           hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                           = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "A", dataType, &aStrides, &aDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "B", dataType, &bStrides, &bDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "C", dataType, &cStrides, &cDims));

    const auto matmulAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateMatmulAttributes(builder,
                                                                       1, // A tensor uid
                                                                       2, // B tensor uid
                                                                       3 // C tensor uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "matmul",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes,
        matmulAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// Builds a valid block-scale dequant + dequant + matmul ("MX") graph: two
// BlockScaleDequantize nodes feeding a Matmul. Defaults give a canonical
// VEC32-compliant shape; pass wrong dims/strides/dtypes/blockSize to produce
// negative cases. Set swapDequantOrder to emit the dequant nodes B-then-A, or
// withEpilogue to append a Pointwise(RELU_FWD) node consuming C.
inline flatbuffers::FlatBufferBuilder
    createValidMxMatmulGraph(const std::vector<int64_t>& xADims = {32, 128},
                             const std::vector<int64_t>& xAStrides = {1, 32},
                             const std::vector<int64_t>& xBDims = {128, 32},
                             const std::vector<int64_t>& xBStrides = {32, 1},
                             const std::vector<int64_t>& cDims = {32, 32},
                             const std::vector<int64_t>& cStrides = {32, 1},
                             const std::vector<int64_t>& scaleADims = {32, 4},
                             const std::vector<int64_t>& scaleBDims = {4, 32},
                             hipdnn_flatbuffers_sdk::data_objects::DataType xType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3,
                             hipdnn_flatbuffers_sdk::data_objects::DataType cType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
                             hipdnn_flatbuffers_sdk::data_objects::DataType scaleAType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E8M0,
                             hipdnn_flatbuffers_sdk::data_objects::DataType scaleBType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E8M0,
                             hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                             int32_t blockSize = 32,
                             bool withEpilogue = false,
                             bool swapDequantOrder = false,
                             hipdnn_flatbuffers_sdk::data_objects::DataType xTypeB
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                             const std::vector<int64_t>& scaleAStridesIn = {},
                             const std::vector<int64_t>& scaleBStridesIn = {})
{
    // B's input type defaults to A's (xType); pass xTypeB to build a mixed A/B
    // graph (e.g. FP8 OCP A + FP4 B), which the MX path supports. Scale strides
    // default to row-major; pass scaleAStridesIn/scaleBStridesIn to override.
    const auto effectiveXTypeB
        = (xTypeB == hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET) ? xType : xTypeB;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    // Row-major contiguous strides for a shape; used for the derived virtual dequant
    // outputs and, unless overridden, the scale tensors.
    const auto rowMajorStrides = [](const std::vector<int64_t>& dims) {
        std::vector<int64_t> strides(dims.size(), 1);
        for(size_t i = dims.size() - 1; i > 0; --i)
        {
            strides[i - 1] = strides[i] * dims[i];
        }
        return strides;
    };

    int64_t uid = 1;

    // A input (non-virtual)
    const int64_t xAUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, xAUid, "x_a", xType, &xAStrides, &xADims));

    // A scale (non-virtual)
    const std::vector<int64_t> scaleAStrides
        = scaleAStridesIn.empty() ? rowMajorStrides(scaleADims) : scaleAStridesIn;
    const int64_t scaleAUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, scaleAUid, "scale_a", scaleAType, &scaleAStrides, &scaleADims));

    // A dequant output (virtual fused intermediate); logical shape mirrors A.
    const std::vector<int64_t> yAStrides = rowMajorStrides(xADims);
    const int64_t yAUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        yAUid,
        "y_a",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &yAStrides,
        &xADims,
        true));

    // B input (non-virtual)
    const int64_t xBUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, xBUid, "x_b", effectiveXTypeB, &xBStrides, &xBDims));

    // B scale (non-virtual)
    const std::vector<int64_t> scaleBStrides
        = scaleBStridesIn.empty() ? rowMajorStrides(scaleBDims) : scaleBStridesIn;
    const int64_t scaleBUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, scaleBUid, "scale_b", scaleBType, &scaleBStrides, &scaleBDims));

    // B dequant output (virtual fused intermediate); logical shape mirrors B.
    const std::vector<int64_t> yBStrides = rowMajorStrides(xBDims);
    const int64_t yBUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        yBUid,
        "y_b",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &yBStrides,
        &xBDims,
        true));

    // Output C. Virtual only when an epilogue node consumes it.
    const int64_t cUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, cUid, "c", cType, &cStrides, &cDims, withEpilogue));

    int64_t epilogueOutUid = 0;
    if(withEpilogue)
    {
        const std::vector<int64_t> eStrides = rowMajorStrides(cDims);
        epilogueOutUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, epilogueOutUid, "relu_out", cType, &eStrides, &cDims));
    }

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    const std::vector<int32_t> blockSizeVec = {blockSize};
    const auto deqAttrA
        = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributesDirect(
            builder, xAUid, scaleAUid, yAUid, &blockSizeVec, false);
    const auto deqNodeA = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "deq_a",
        computeType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        deqAttrA.Union());

    const auto deqAttrB
        = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributesDirect(
            builder, xBUid, scaleBUid, yBUid, &blockSizeVec, false);
    const auto deqNodeB = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "deq_b",
        computeType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        deqAttrB.Union());

    if(swapDequantOrder)
    {
        nodes.push_back(deqNodeB);
        nodes.push_back(deqNodeA);
    }
    else
    {
        nodes.push_back(deqNodeA);
        nodes.push_back(deqNodeB);
    }

    const auto matmulAttr
        = hipdnn_flatbuffers_sdk::data_objects::CreateMatmulAttributes(builder, yAUid, yBUid, cUid);
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "matmul",
        computeType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes,
        matmulAttr.Union()));

    if(withEpilogue)
    {
        const auto pointwiseAttributes
            = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
                builder,
                hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                flatbuffers::nullopt, // relu_lower_clip
                flatbuffers::nullopt, // relu_upper_clip
                flatbuffers::nullopt, // relu_lower_clip_slope
                flatbuffers::nullopt, // axis_tensor_uid
                cUid, // in_0_tensor_uid (C)
                flatbuffers::nullopt, // in_1_tensor_uid
                flatbuffers::nullopt, // in_2_tensor_uid
                epilogueOutUid); // out_0_tensor_uid
        nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
            builder,
            "relu_fwd",
            computeType,
            hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
            pointwiseAttributes.Union()));
    }

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "mx_matmul_test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidLayernormFpropGraph(const std::vector<int64_t>& strides = {588, 196, 14, 1},
                                   const std::vector<int64_t>& dims = {1, 3, 14, 14},
                                   hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                                   = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                   hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                                   = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                   bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    // For LayerNorm, scale and bias match the normalized dimensions
    // E.g., for input [N, C, H, W] and normalizedDimCount of 3, normalized dims are [C, H, W] and stat dims are [N].
    const std::vector<int64_t> normalizedDims(dims.begin() + 1, dims.end());
    const std::vector<int64_t> normalizedStrides
        = hipdnn_data_sdk::utilities::generateStrides(normalizedDims);

    // Required tensors
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "scale", inputDataType, &normalizedStrides, &normalizedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 4, "bias", inputDataType, &normalizedStrides, &normalizedDims));

    // Epsilon (pass-by-value)
    const std::vector<int64_t> passByValueDims = {1};
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        5,
        "epsilon",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &passByValueDims,
        &passByValueDims,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    const auto layernormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateLayernormAttributes(builder,
                                                                          1, // x tensor uid
                                                                          3, // scale tensor uid
                                                                          4, // bias tensor uid
                                                                          5, // epsilon tensor uid
                                                                          2, // y tensor uid
                                                                          3 // normalizedDimCount
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "layernorm",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormAttributes,
        layernormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

/// A tensor in a spec-driven LayerNorm graph. Flags can deliberately omit fields
/// or the tensor itself so applicability tests can submit malformed graphs.
struct LayernormTensorSpec
{
    int64_t uid;
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType;
    std::vector<int64_t> dims;
    std::optional<std::vector<int64_t>> strides = std::nullopt;
    bool omitStrides = false;
    bool isVirtual = false;
    bool omitDims = false;
    bool isRuntimePassByValue = false;
    std::optional<double> bakedValue = std::nullopt;
    bool bakedValueAsDouble = false;
    std::optional<int64_t> raggedOffsetTensorUid = std::nullopt;
    bool inGraph = true;
};

/// Defaults to a packed FP32 LayerNorm over the trailing three dimensions, without saved stats.
struct LayernormFwdGraphSpec
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;
    using NormFwdPhase = hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;

    LayernormTensorSpec x{1, DataType::FLOAT, {2, 3, 4, 4}};
    LayernormTensorSpec scale{2, DataType::FLOAT, {}};
    LayernormTensorSpec bias{3, DataType::FLOAT, {}};
    LayernormTensorSpec epsilon{
        4, DataType::FLOAT, {1}, std::nullopt, false, false, false, false, 1e-5};
    LayernormTensorSpec y{5, DataType::FLOAT, {}};
    std::optional<LayernormTensorSpec> mean;
    std::optional<LayernormTensorSpec> invVariance;
    int64_t normalizedDimCount = 3;
    NormFwdPhase phase = NormFwdPhase::INFERENCE;
    DataType computeDataType = DataType::FLOAT;
    bool overrideShapeEnabled = false;
    uint32_t nodeCount = 1;
};

/// Encode a LayerNorm graph for tests of applicability and bindings. Empty y,
/// affine or statistic shapes use graph-derived defaults; graph tensor uids are
/// unique, so an aliased tensor whose uid was already emitted is emitted once.
/// Explicitly supplied malformed inputs are serialized without validation.
inline flatbuffers::FlatBufferBuilder createLayernormFwdGraph(const LayernormFwdGraphSpec& spec
                                                              = {})
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    using data_objects::DataType;

    const auto& xDims = spec.x.dims;
    const auto rank = static_cast<int64_t>(xDims.size());
    const auto k = std::clamp(spec.normalizedDimCount, int64_t{0}, rank);
    const auto split = xDims.end() - k;
    std::vector<int64_t> defaultScaleDims;
    if(spec.scale.dims.empty())
    {
        defaultScaleDims.reserve(xDims.size());
        defaultScaleDims.assign(static_cast<size_t>(rank - k), 1);
        defaultScaleDims.insert(defaultScaleDims.end(), split, xDims.end());
    }
    const auto& scaleDims = spec.scale.dims.empty() ? defaultScaleDims : spec.scale.dims;
    const auto& biasDims = spec.bias.dims.empty() ? scaleDims : spec.bias.dims;
    const auto& yDims = spec.y.dims.empty() ? xDims : spec.y.dims;
    const auto& yStrides = spec.y.dims.empty() && !spec.y.strides ? spec.x.strides : spec.y.strides;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.reserve(7);
    std::vector<int64_t> emittedUids;
    emittedUids.reserve(7);

    const auto addTensor = [&](const LayernormTensorSpec& tensor,
                               const char* name,
                               const std::vector<int64_t>& dims,
                               const std::optional<std::vector<int64_t>>& explicitStrides) {
        if(!tensor.inGraph
           || std::find(emittedUids.begin(), emittedUids.end(), tensor.uid) != emittedUids.end())
        {
            return;
        }
        emittedUids.push_back(tensor.uid);
        std::vector<int64_t> packed;
        const std::vector<int64_t>* strides = nullptr;
        if(!tensor.omitStrides)
        {
            if(explicitStrides)
            {
                strides = &*explicitStrides;
            }
            else
            {
                packed.resize(dims.size());
                int64_t count = 1;
                for(size_t i = dims.size(); i > 0; --i)
                {
                    const auto dim = dims[i - 1];
                    if(dim <= 0 || count > std::numeric_limits<int64_t>::max() / dim)
                    {
                        throw std::invalid_argument(
                            "Malformed LayerNorm fixture requires explicit strides");
                    }
                    packed[i - 1] = count;
                    count *= dim;
                }
                strides = &packed;
            }
        }

        using data_objects::TensorValue;
        auto valueType = TensorValue::NONE;
        flatbuffers::Offset<void> value;
        if(tensor.bakedValue)
        {
            const auto baked = *tensor.bakedValue;
            switch(tensor.bakedValueAsDouble ? DataType::DOUBLE : tensor.dataType)
            {
            case DataType::FLOAT:
                valueType = TensorValue::Float32Value;
                value = builder.CreateStruct(data_objects::Float32Value(static_cast<float>(baked)))
                            .Union();
                break;
            case DataType::DOUBLE:
                valueType = TensorValue::Float64Value;
                value = builder.CreateStruct(data_objects::Float64Value(baked)).Union();
                break;
            case DataType::HALF:
                valueType = TensorValue::Float16Value;
                value = builder.CreateStruct(data_objects::Float16Value(static_cast<float>(baked)))
                            .Union();
                break;
            case DataType::BFLOAT16:
                valueType = TensorValue::BFloat16Value;
                value = builder.CreateStruct(data_objects::BFloat16Value(static_cast<float>(baked)))
                            .Union();
                break;
            default:
                throw std::invalid_argument("Unsupported baked value type in LayerNorm fixture");
            }
        }
        tensors.push_back(
            data_objects::CreateTensorAttributesDirect(builder,
                                                       tensor.uid,
                                                       name,
                                                       tensor.dataType,
                                                       strides,
                                                       tensor.omitDims ? nullptr : &dims,
                                                       tensor.isVirtual,
                                                       valueType,
                                                       value,
                                                       tensor.isRuntimePassByValue,
                                                       tensor.raggedOffsetTensorUid));
    };

    addTensor(spec.x, "x", xDims, spec.x.strides);
    addTensor(spec.scale, "scale", scaleDims, spec.scale.strides);
    addTensor(spec.bias, "bias", biasDims, spec.bias.strides);
    addTensor(spec.epsilon, "epsilon", spec.epsilon.dims, spec.epsilon.strides);
    addTensor(spec.y, "y", yDims, yStrides);
    std::vector<int64_t> defaultStatDims;
    if((spec.mean && spec.mean->inGraph && spec.mean->dims.empty())
       || (spec.invVariance && spec.invVariance->inGraph && spec.invVariance->dims.empty()))
    {
        defaultStatDims.resize(xDims.size(), 1);
        std::copy(xDims.begin(), split, defaultStatDims.begin());
    }
    const auto addStat = [&](const std::optional<LayernormTensorSpec>& stat, const char* name) {
        if(stat)
        {
            const auto& dims = stat->dims.empty() ? defaultStatDims : stat->dims;
            addTensor(*stat, name, dims, stat->strides);
        }
    };
    addStat(spec.mean, "mean");
    addStat(spec.invVariance, "inv_variance");
    const auto uid
        = [](const std::optional<LayernormTensorSpec>& tensor) -> flatbuffers::Optional<int64_t> {
        return tensor ? flatbuffers::Optional<int64_t>(tensor->uid) : flatbuffers::nullopt;
    };
    const auto attributes = data_objects::CreateLayernormAttributes(builder,
                                                                    spec.x.uid,
                                                                    spec.scale.uid,
                                                                    spec.bias.uid,
                                                                    spec.epsilon.uid,
                                                                    spec.y.uid,
                                                                    spec.normalizedDimCount,
                                                                    uid(spec.mean),
                                                                    uid(spec.invVariance),
                                                                    spec.phase);
    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.reserve(spec.nodeCount);
    for(uint32_t i = 0; i < spec.nodeCount; ++i)
    {
        const auto nodeName
            = spec.nodeCount == 1 ? std::string("layernorm") : ("layernorm_" + std::to_string(i));
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           nodeName.c_str(),
                                           spec.computeDataType,
                                           data_objects::NodeAttributes::LayernormAttributes,
                                           attributes.Union()));
    }
    const auto graph = data_objects::CreateGraphDirect(builder,
                                                       "test",
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       &tensors,
                                                       &nodes,
                                                       flatbuffers::nullopt,
                                                       spec.overrideShapeEnabled);
    builder.Finish(graph);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidLayernormBwdGraph(const std::vector<int64_t>& strides = {588, 196, 14, 1},
                                 const std::vector<int64_t>& dims = {1, 3, 14, 14},
                                 bool hasOptionalAttributes = true,
                                 hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    // For LayerNorm, scale and bias match the normalized dimensions
    // E.g., for input [N, C, H, W] and normalizedDimCount of 3, normalized dims are [C, H, W] and stat dims are [N].
    const std::vector<int64_t> normalizedDims(dims.begin() + 1, dims.end());
    const std::vector<int64_t> normalizedStrides
        = hipdnn_data_sdk::utilities::generateStrides(normalizedDims);
    const std::vector<int64_t> statDims(dims.begin(), dims.begin() + 1);
    const std::vector<int64_t> statStrides = hipdnn_data_sdk::utilities::generateStrides(statDims);

    // Required tensors
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "dy", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "dx", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 4, "scale", inputDataType, &normalizedStrides, &normalizedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 7, "dscale", inputDataType, &normalizedStrides, &normalizedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 8, "dbias", inputDataType, &normalizedStrides, &normalizedDims));

    if(hasOptionalAttributes)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 5, "mean", inputDataType, &statStrides, &statDims));

        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, 6, "inv_variance", inputDataType, &statStrides, &statDims));

        // Epsilon (pass-by-value)
        const std::vector<int64_t> passByValueDims = {1};
        const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                9,
                "epsilon",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &passByValueDims,
                &passByValueDims,
                false,
                hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
                builder.CreateStruct(epsilonVal).Union()));
    }

    const auto layernormBackwardAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateLayernormBackwardAttributes(
            builder,
            1, // dy tensor uid
            2, // x tensor uid
            4, // scale tensor uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(5)
                                  : flatbuffers::nullopt, // mean tensor uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(6)
                                  : flatbuffers::nullopt, // rstd tensor uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(9)
                                  : flatbuffers::nullopt, // epsilon tensor uid
            3, // dx tensor uid
            7, // dscale tensor uid
            8, // dbias tensor uid
            3 // normalizedDimCount
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "layernorm_bwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormBackwardAttributes,
        layernormBackwardAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidRMSNormGraph(const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
                            const std::vector<int64_t>& dims = {1, 3, 224, 224},
                            hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                            bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    std::vector<int64_t> derivedDims(dims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis

    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value)
    const std::vector<int64_t> passByValueDims = {1};
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "epsilon",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &passByValueDims,
        &passByValueDims,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    const auto rmsnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormAttributes(builder,
                                                                        1, // x uid
                                                                        3, // scale uid
                                                                        4, // epsilon uid
                                                                        2 // y uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormAttributes,
        rmsnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidRMSNormActivationGraph(const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
                                      const std::vector<int64_t>& dims = {1, 3, 224, 224},
                                      hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                                      = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                      hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                                      = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                      bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    std::vector<int64_t> derivedDims(dims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis

    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims, true));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // Epsilon (pass-by-value)
    const std::vector<int64_t> passByValueDims = {1};
    const hipdnn_flatbuffers_sdk::data_objects::Float32Value epsilonVal(1e-5f);
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "epsilon",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &passByValueDims,
        &passByValueDims,
        false,
        hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
        builder.CreateStruct(epsilonVal).Union()));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 5, "yActiv", inputDataType, &strides, &dims));

    const auto rmsnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormAttributes(builder,
                                                                        1, // x uid
                                                                        3, // scale uid
                                                                        4, // epsilon uid
                                                                        2 // y uid
        );

    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            0.1f,
            0.5f,
            std::nullopt,
            std::nullopt,
            2, // y uid
            std::nullopt,
            std::nullopt,
            5, // yActiv uid
            std::nullopt,
            std::nullopt,
            std::nullopt);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormAttributes,
        rmsnormAttributes.Union());
    nodes.push_back(node);
    const auto nodePointwise = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "pointwise",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union());
    nodes.push_back(nodePointwise);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidRMSNormBwdGraph(const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
                               const std::vector<int64_t>& dims = {2, 3, 224, 224},
                               bool hasOptionalAttributes = true,
                               hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                               = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                               hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                               = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                               bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    std::vector<int64_t> derivedDims(dims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // inv_rms stat shape is [N, 1, 1, 1, ...] when scale is [1, C, H, W ..]
    std::vector<int64_t> statDims(dims.size(), 1);
    statDims[0] = dims[0];
    const std::vector<int64_t> statStrides = hipdnn_data_sdk::utilities::generateStrides(
        statDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // dy (gradient of output)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "dy", inputDataType, &strides, &dims));

    // x (original input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "x", inputDataType, &strides, &dims));

    // scale
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // dx (gradient of input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 4, "dx", inputDataType, &strides, &dims));

    // dscale (gradient of scale)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        5,
        "dscale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // inv_rms (inverse RMS from forward pass)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "inv_rms",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &statStrides,
        &statDims));

    if(hasOptionalAttributes)
    {
        // dbias (gradient of bias)
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                7,
                "dbias",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
    }

    const auto rmsnormBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormBackwardAttributes(
            builder,
            1, // dy uid
            2, // x uid
            3, // scale uid
            6, // inv_rms uid
            4, // dx uid
            5, // dscale uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(7)
                                  : flatbuffers::nullopt // dbias uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm_bwd",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormBackwardAttributes,
        rmsnormBwdAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidRMSNormBwdActivationGraph(
    const std::vector<int64_t>& strides = {150528, 50176, 224, 1},
    const std::vector<int64_t>& dims = {2, 3, 224, 224},
    bool hasOptionalAttributes = true,
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    bool overrideShapeEnabled = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    std::vector<int64_t> derivedDims(dims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // inv_rms stat shape is [N, 1, 1, 1, ...] when scale is [1, C, H, W ..]
    std::vector<int64_t> statDims(dims.size(), 1);
    statDims[0] = dims[0];
    const std::vector<int64_t> statStrides = hipdnn_data_sdk::utilities::generateStrides(
        statDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // dy (gradient of output)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "dy", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", inputDataType, &strides, &dims));

    // x (original input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "x", inputDataType, &strides, &dims));

    // scale
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // dx (gradient of input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 5, "dx", inputDataType, &strides, &dims));

    // dscale (gradient of scale)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "dscale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &derivedStrides,
        &derivedDims));

    // inv_rms (inverse RMS from forward pass)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        7,
        "inv_rms",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &statStrides,
        &statDims));

    if(hasOptionalAttributes)
    {
        // dbias (gradient of bias)
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                8,
                "dbias",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &derivedStrides,
                &derivedDims));
    }

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 9, "dyActiv", inputDataType, &strides, &dims, true));

    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_BWD,
            0.1f,
            0.5f,
            std::nullopt,
            std::nullopt,
            1, // dy uid
            2, // y uid
            std::nullopt,
            9, // dyActiv uid
            std::nullopt,
            std::nullopt,
            std::nullopt);

    const auto rmsnormBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormBackwardAttributes(
            builder,
            9, // dy uid
            3, // x uid
            4, // scale uid
            7, // inv_rms uid
            5, // dx uid
            6, // dscale uid
            hasOptionalAttributes ? flatbuffers::Optional<int64_t>(8)
                                  : flatbuffers::nullopt // dbias uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto nodePointwise = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "pointwise",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union());
    nodes.push_back(nodePointwise);
    const auto nodeBwd = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm_bwd",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormBackwardAttributes,
        rmsnormBwdAttributes.Union());
    nodes.push_back(nodeBwd);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidMatmulBiasActivGraph(const std::vector<int64_t>& aDims = {4, 8},
                                    const std::vector<int64_t>& aStrides = {8, 1},
                                    const std::vector<int64_t>& bDims = {8, 5},
                                    const std::vector<int64_t>& bStrides = {5, 1},
                                    const std::vector<int64_t>& cDims = {4, 5},
                                    const std::vector<int64_t>& cStrides = {5, 1},
                                    bool doBias = true,
                                    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activMode
                                    = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
                                    std::optional<float> reluLowerClip = std::nullopt,
                                    std::optional<float> reluUpperClip = std::nullopt,
                                    std::optional<float> swishBeta = std::nullopt,
                                    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                    std::optional<float> reluLowerClipSlope = std::nullopt,
                                    bool biasInFirstOperand = false)
{
    flatbuffers::FlatBufferBuilder builder;

    // A fused intermediate is virtual: the matmul output when a bias or activation follows,
    // the bias output when an activation follows.
    const bool hasActivation
        = activMode != hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET;
    const bool matmulOutputVirtual = doBias || hasActivation;
    const bool biasOutputVirtual = doBias && hasActivation;

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;
    int64_t tensorUid = 1;

    const auto aTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, aTensorUid, "A", dataType, &aStrides, &aDims));

    const auto bTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, bTensorUid, "B", dataType, &bStrides, &bDims));

    const auto cMatmulTensorUid = tensorUid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, cMatmulTensorUid, "C_matmul", dataType, &cStrides, &cDims, matmulOutputVirtual));

    int64_t biasTensorUid;
    int64_t cBiasTensorUid;
    if(doBias)
    {
        const auto biasDims = hipdnn_data_sdk::utilities::getDerivedShape(cDims);
        const auto biasStrides = hipdnn_data_sdk::utilities::generateStrides(
            biasDims, hipdnn_data_sdk::utilities::extractStrideOrder(cDims));

        biasTensorUid = tensorUid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, biasTensorUid, "bias", dataType, &biasStrides, &biasDims));
        cBiasTensorUid = tensorUid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, cBiasTensorUid, "C_bias", dataType, &cStrides, &cDims, biasOutputVirtual));
    }

    const auto cTensorUid = tensorUid;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, cTensorUid, "C", dataType, &cStrides, &cDims));

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: MatMul
    const auto matmulAttributes = hipdnn_flatbuffers_sdk::data_objects::CreateMatmulAttributes(
        builder, aTensorUid, bTensorUid, cMatmulTensorUid);
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "matmul",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes,
        matmulAttributes.Union()));

    // Node 1: Bias (optional)
    if(doBias)
    {
        const auto biasAttributes = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            biasInFirstOperand ? biasTensorUid : cMatmulTensorUid,
            biasInFirstOperand ? cMatmulTensorUid : biasTensorUid,
            flatbuffers::nullopt,
            cBiasTensorUid);
        nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
            builder,
            "bias",
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
            biasAttributes.Union()));
    }

    // Node 2: Activation (supports RELU_FWD, GELU_FWD, SWISH_FWD, etc.)
    if(activMode != hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::UNSET)
    {
        const auto activAttributes
            = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
                builder,
                activMode,
                reluLowerClip,
                reluUpperClip,
                reluLowerClipSlope,
                flatbuffers::nullopt, // axis_tensor_uid
                doBias ? cBiasTensorUid : cMatmulTensorUid,
                flatbuffers::nullopt, // in_1_tensor_uid
                flatbuffers::nullopt, // in_2_tensor_uid
                cTensorUid,
                swishBeta); // swish_beta
        nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
            builder,
            "activation",
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
            activAttributes.Union()));
    }

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

/// Which sides of an SDPA forward graph carry a cumulative sequence length tensor.
enum class CuSeqLenSides
{
    NONE,
    Q,
    KV,
    BOTH,
};

inline flatbuffers::FlatBufferBuilder
    createValidSdpaFwdGraph(const std::vector<int64_t>& qDims,
                            const std::vector<int64_t>& qStrides,
                            const std::vector<int64_t>& kDims,
                            const std::vector<int64_t>& kStrides,
                            const std::vector<int64_t>& vDims,
                            const std::vector<int64_t>& vStrides,
                            const std::vector<int64_t>& oDims,
                            const std::vector<int64_t>& oStrides,
                            hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType,
                            bool withAttnMask = false,
                            bool withScale = false,
                            bool withStats = false,
                            bool alibiMask = false,
                            bool paddingMask = false,
                            bool causalMask = false,
                            bool overrideShapeEnabled = false,
                            hipdnn_flatbuffers_sdk::data_objects::DataType mmaCoreMode
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                            CuSeqLenSides cuSeqLenSides = CuSeqLenSides::NONE)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    int64_t uid = 1;

    const auto qUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, qUid, "q", inputDataType, &qStrides, &qDims));

    const auto kUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, kUid, "k", inputDataType, &kStrides, &kDims));

    const auto vUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, vUid, "v", inputDataType, &vStrides, &vDims));

    const auto oUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, oUid, "o", inputDataType, &oStrides, &oDims));

    flatbuffers::Optional<int64_t> attnMaskUid = flatbuffers::nullopt;
    if(withAttnMask)
    {
        // attn_mask: [batch, num_heads, seq_q, seq_kv]
        const std::vector<int64_t> attnMaskDims = {qDims[0], qDims[1], qDims[2], kDims[2]};
        const std::vector<int64_t> attnMaskStrides
            = {qDims[1] * qDims[2] * kDims[2], qDims[2] * kDims[2], kDims[2], 1};
        const auto maskUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder, maskUid, "attn_mask", inputDataType, &attnMaskStrides, &attnMaskDims));
        attnMaskUid = flatbuffers::Optional<int64_t>(maskUid);
    }

    flatbuffers::Optional<int64_t> scaleUid = flatbuffers::nullopt;
    if(withScale)
    {
        const std::vector<int64_t> passByValueDims = {1};
        const hipdnn_flatbuffers_sdk::data_objects::Float32Value scaleVal(1.0f);
        const auto sUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                sUid,
                "scale",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &passByValueDims,
                &passByValueDims,
                false,
                hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
                builder.CreateStruct(scaleVal).Union()));
        scaleUid = flatbuffers::Optional<int64_t>(sUid);
    }

    flatbuffers::Optional<int64_t> statsUid = flatbuffers::nullopt;
    if(withStats)
    {
        // stats: [batch, num_heads, seq_q, 1]
        const std::vector<int64_t> statsDims = {qDims[0], qDims[1], qDims[2], 1};
        const std::vector<int64_t> statsStrides = {qDims[1] * qDims[2], qDims[2], 1, 1};
        const auto stUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                stUid,
                "stats",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &statsStrides,
                &statsDims));
        statsUid = flatbuffers::Optional<int64_t>(stUid);
    }

    flatbuffers::Optional<int64_t> cuSeqLenQUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> cuSeqLenKvUid = flatbuffers::nullopt;
    const bool withCuSeqLenQ
        = cuSeqLenSides == CuSeqLenSides::Q || cuSeqLenSides == CuSeqLenSides::BOTH;
    const bool withCuSeqLenKv
        = cuSeqLenSides == CuSeqLenSides::KV || cuSeqLenSides == CuSeqLenSides::BOTH;
    // cu_seq_len_q / cu_seq_len_kv: INT32 [batch + 1, 1, 1, 1]
    const std::vector<int64_t> cuSeqLenDims = {qDims[0] + 1, 1, 1, 1};
    const std::vector<int64_t> cuSeqLenStrides = {1, 1, 1, 1};
    const auto addCuSeqLen
        = [&](bool enabled, const char* name, flatbuffers::Optional<int64_t>& uidOut) {
              if(!enabled)
              {
                  return;
              }
              const auto cuUid = uid++;
              tensorAttributes.push_back(
                  hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                      builder,
                      cuUid,
                      name,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                      &cuSeqLenStrides,
                      &cuSeqLenDims));
              uidOut = flatbuffers::Optional<int64_t>(cuUid);
          };
    addCuSeqLen(withCuSeqLenQ, "cu_seq_len_q", cuSeqLenQUid);
    addCuSeqLen(withCuSeqLenKv, "cu_seq_len_kv", cuSeqLenKvUid);

    const auto sdpaAttributes = hipdnn_flatbuffers_sdk::data_objects::CreateSdpaAttributes(
        builder,
        qUid,
        kUid,
        vUid,
        oUid,
        attnMaskUid,
        scaleUid,
        flatbuffers::nullopt, // seq_len_q_tensor_uid
        flatbuffers::nullopt, // seq_len_kv_tensor_uid
        flatbuffers::nullopt, // seed_tensor_uid
        flatbuffers::nullopt, // offset_tensor_uid
        flatbuffers::nullopt, // dropout_mask_tensor_uid
        flatbuffers::nullopt, // dropout_scale_tensor_uid
        flatbuffers::nullopt, // page_table_k_tensor_uid
        flatbuffers::nullopt, // page_table_v_tensor_uid
        flatbuffers::nullopt, // block_mask_tensor_uid
        flatbuffers::nullopt, // sink_token_tensor_uid
        flatbuffers::nullopt, // descale_q_tensor_uid
        flatbuffers::nullopt, // descale_k_tensor_uid
        flatbuffers::nullopt, // descale_v_tensor_uid
        flatbuffers::nullopt, // descale_s_tensor_uid
        flatbuffers::nullopt, // scale_s_tensor_uid
        flatbuffers::nullopt, // scale_o_tensor_uid
        statsUid,
        flatbuffers::nullopt, // max_tensor_uid
        flatbuffers::nullopt, // sum_exp_tensor_uid
        flatbuffers::nullopt, // rng_dump_tensor_uid
        flatbuffers::nullopt, // amax_s_tensor_uid
        flatbuffers::nullopt, // amax_o_tensor_uid
        withStats ? flatbuffers::Optional<bool>(true) : flatbuffers::nullopt, // generate_stats
        alibiMask,
        paddingMask,
        causalMask,
        false, // causal_mask_bottom_right
        flatbuffers::nullopt, // dropout_probability
        flatbuffers::nullopt, // attn_scale_value
        flatbuffers::nullopt, // left_bound
        flatbuffers::nullopt, // right_bound
        flatbuffers::nullopt, // max_seq_len_kv
        hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT,
        mmaCoreMode,
        hipdnn_flatbuffers_sdk::data_objects::AttentionImplementation::AUTO,
        cuSeqLenQUid,
        cuSeqLenKvUid);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "sdpa_fwd",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaAttributes,
        sdpaAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

// Deprecated function without separate compute data type specification for backwards compatibility
inline flatbuffers::FlatBufferBuilder
    createValidSdpaFwdGraph(const std::vector<int64_t>& qDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& qStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& kDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& kStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& vDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& vStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& oDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& oStrides = {8192, 1024, 64, 1},
                            hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
                            bool withAttnMask = false,
                            bool withScale = false,
                            bool withStats = false,
                            bool alibiMask = false,
                            bool paddingMask = false,
                            bool causalMask = false,
                            bool overrideShapeEnabled = false,
                            hipdnn_flatbuffers_sdk::data_objects::DataType mmaCoreMode
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                            CuSeqLenSides cuSeqLenSides = CuSeqLenSides::NONE)
{
    return createValidSdpaFwdGraph(qDims,
                                   qStrides,
                                   kDims,
                                   kStrides,
                                   vDims,
                                   vStrides,
                                   oDims,
                                   oStrides,
                                   dataType,
                                   dataType,
                                   withAttnMask,
                                   withScale,
                                   withStats,
                                   alibiMask,
                                   paddingMask,
                                   causalMask,
                                   overrideShapeEnabled,
                                   mmaCoreMode,
                                   cuSeqLenSides);
}

inline flatbuffers::FlatBufferBuilder createValidBlockScaleQuantizeGraph(
    const std::vector<int64_t>& ioDims = {2, 64, 32, 32},
    const std::vector<int64_t>& ioStrides = {65536, 1024, 32, 1},
    const std::vector<int64_t>& scaleDims = {2, 2, 32, 32},
    const std::vector<int64_t>& scaleStrides = {2048, 1024, 32, 1},
    const int32_t blockSize = 32,
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    flatbuffers::Optional<int64_t> axis = 1)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &ioStrides, &ioDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", outputDataType, &ioStrides, &ioDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "scale", scaleDataType, &scaleStrides, &scaleDims));

    const auto blockScaleQuantizeAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleQuantizeAttributes(
            builder,
            1, // x uid
            2, // y uid
            3, // scale uid
            blockSize, // block_size
            axis,
            false // transpose
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "block_scale_quantize",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleQuantizeAttributes,
        blockScaleQuantizeAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidEngineDetails(int64_t engineId)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto engineDetailsOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineDetails(builder, engineId);
    builder.Finish(engineDetailsOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBlockScaleDequantizeGraph(
    const std::vector<int64_t>& strides = {65536, 2048, 64, 1},
    const std::vector<int64_t>& dims = {2, 32, 32, 64},
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    bool isNegativeScale = false,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> scaleDims = {2, 32, 32, 2};
    const std::vector<int64_t> scaleStrides = {2048, 64, 2, 1};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "scale", scaleDataType, &scaleStrides, &scaleDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "y", outputDataType, &strides, &dims));

    const std::vector<int32_t> blockSize = {32};
    const auto blockSizeVector = builder.CreateVector(blockSize);

    const auto blockScaleDequantizeAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributes(
            builder,
            1, // x uid
            2, // scale uid
            3, // y uid
            blockSizeVector,
            isNegativeScale);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "block_scale_dequantize",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        blockScaleDequantizeAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidBlockScaleDequantizeMxGraph(
    hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleDataType,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> dims = {1, 4};
    const std::vector<int64_t> strides = {4, 1};
    const std::vector<int64_t> scaleDims = {1, 2};
    const std::vector<int64_t> scaleStrides = {2, 1};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", inputDataType, &strides, &dims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "scale", scaleDataType, &scaleStrides, &scaleDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "y", outputDataType, &strides, &dims));

    const std::vector<int32_t> blockSize = {2};
    const auto blockSizeVector = builder.CreateVector(blockSize);

    const auto blockScaleDequantizeAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBlockScaleDequantizeAttributes(
            builder, 1, 2, 3, blockSizeVector, false);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "block_scale_dequantize",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes,
        blockScaleDequantizeAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidSdpaBwdGraph(const std::vector<int64_t>& qDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& qStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& kDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& kStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& vDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& vStrides = {8192, 1024, 64, 1},
                            const std::vector<int64_t>& oDims = {2, 8, 16, 64},
                            const std::vector<int64_t>& oStrides = {8192, 1024, 64, 1},
                            hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                            = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
                            bool withScale = false,
                            bool alibiMask = false,
                            bool paddingMask = false,
                            bool causalMask = false,
                            bool overrideShapeEnabled = false,
                            bool withSinkToken = false,
                            bool withDsinkToken = false,
                            bool withRngDump = false,
                            bool isDeterministicAlgorithm = false,
                            flatbuffers::Optional<int64_t> maxTotalSeqLenQ = flatbuffers::nullopt,
                            flatbuffers::Optional<int64_t> maxTotalSeqLenKv = flatbuffers::nullopt)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    int64_t uid = 1;

    const auto qUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, qUid, "q", dataType, &qStrides, &qDims));

    const auto kUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, kUid, "k", dataType, &kStrides, &kDims));

    const auto vUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, vUid, "v", dataType, &vStrides, &vDims));

    const auto oUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, oUid, "o", dataType, &oStrides, &oDims));

    // dO has same shape as O
    const auto doUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, doUid, "do", dataType, &oStrides, &oDims));

    // Stats: [batch, num_heads, seq_q, 1]
    const std::vector<int64_t> statsDims = {qDims[0], qDims[1], qDims[2], 1};
    const std::vector<int64_t> statsStrides = {qDims[1] * qDims[2], qDims[2], 1, 1};
    const auto statsUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        statsUid,
        "stats",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &statsStrides,
        &statsDims));

    // Output gradient tensors (same shapes as Q, K, V)
    const auto dqUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, dqUid, "dq", dataType, &qStrides, &qDims));

    const auto dkUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, dkUid, "dk", dataType, &kStrides, &kDims));

    const auto dvUid = uid++;
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, dvUid, "dv", dataType, &vStrides, &vDims));

    flatbuffers::Optional<int64_t> scaleUid = flatbuffers::nullopt;
    if(withScale)
    {
        const std::vector<int64_t> passByValueDims = {1};
        const hipdnn_flatbuffers_sdk::data_objects::Float32Value scaleVal(1.0f);
        const auto sUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                sUid,
                "scale",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &passByValueDims,
                &passByValueDims,
                false,
                hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value,
                builder.CreateStruct(scaleVal).Union()));
        scaleUid = flatbuffers::Optional<int64_t>(sUid);
    }

    // Sink and its gradient: [1, H_q, 1, 1] FLOAT; rng_dump: [B, H_q, S_q, S_kv] FLOAT.
    flatbuffers::Optional<int64_t> sinkTokenUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> dsinkTokenUid = flatbuffers::nullopt;
    flatbuffers::Optional<int64_t> rngDumpUid = flatbuffers::nullopt;
    const std::vector<int64_t> sinkDims = {1, qDims[1], 1, 1};
    const std::vector<int64_t> sinkStrides = {qDims[1], 1, 1, 1};
    if(withSinkToken)
    {
        const auto sUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                sUid,
                "sink_token",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &sinkStrides,
                &sinkDims));
        sinkTokenUid = flatbuffers::Optional<int64_t>(sUid);
    }
    if(withDsinkToken)
    {
        const auto dsUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                dsUid,
                "dsink_token",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &sinkStrides,
                &sinkDims));
        dsinkTokenUid = flatbuffers::Optional<int64_t>(dsUid);
    }
    if(withRngDump)
    {
        const std::vector<int64_t> rngDumpDims = {qDims[0], qDims[1], qDims[2], kDims[2]};
        const std::vector<int64_t> rngDumpStrides
            = {qDims[1] * qDims[2] * kDims[2], qDims[2] * kDims[2], kDims[2], 1};
        const auto rUid = uid++;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                rUid,
                "rng_dump",
                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                &rngDumpStrides,
                &rngDumpDims));
        rngDumpUid = flatbuffers::Optional<int64_t>(rUid);
    }

    const auto sdpaBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateSdpaBackwardAttributes(
            builder,
            qUid,
            kUid,
            vUid,
            oUid,
            doUid,
            statsUid,
            dqUid,
            dkUid,
            dvUid,
            scaleUid,
            flatbuffers::nullopt, // attn_mask_tensor_uid
            flatbuffers::nullopt, // seq_len_q_tensor_uid
            flatbuffers::nullopt, // seq_len_kv_tensor_uid
            flatbuffers::nullopt, // seed_tensor_uid
            flatbuffers::nullopt, // offset_tensor_uid
            flatbuffers::nullopt, // dropout_mask_tensor_uid
            flatbuffers::nullopt, // dropout_scale_tensor_uid
            flatbuffers::nullopt, // dropout_scale_inv_tensor_uid
            flatbuffers::nullopt, // dbias_tensor_uid
            alibiMask,
            paddingMask,
            causalMask,
            false, // causal_mask_bottom_right
            flatbuffers::nullopt, // dropout_probability
            flatbuffers::nullopt, // attn_scale_value
            flatbuffers::nullopt, // left_bound
            flatbuffers::nullopt, // right_bound
            hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT,
            sinkTokenUid,
            dsinkTokenUid,
            rngDumpUid,
            isDeterministicAlgorithm,
            maxTotalSeqLenQ,
            maxTotalSeqLenKv);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "sdpa_bwd",
        dataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaBackwardAttributes,
        sdpaBwdAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes,
        flatbuffers::nullopt,
        overrideShapeEnabled);
    builder.Finish(graphOffset);
    return builder;
}

/// A one-node custom op graph, input uid 1 to output uid 2; @p declaredFlops sets the node's
/// declared work when given.
inline flatbuffers::FlatBufferBuilder
    createValidCustomOpGraph(flatbuffers::Optional<int64_t> declaredFlops = flatbuffers::nullopt)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> dims = {4, 8};
    const std::vector<int64_t> strides = {8, 1};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "input_0",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        2,
        "output_0",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims));

    const std::vector<int64_t> inputUids = {1};
    const std::vector<int64_t> outputUids = {2};
    const std::vector<uint8_t> data = {0x01, 0x02};

    const auto customOpAttr = hipdnn_flatbuffers_sdk::data_objects::CreateCustomOpAttributesDirect(
        builder, "my_plugin_op", &inputUids, &outputUids, &data, declaredFlops);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "custom_op",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::CustomOpAttributes,
        customOpAttr.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// One of the two tensors of a single-node reduction graph built by createReductionGraph().
struct ReductionTensorSpec
{
    // A dense, non-virtual tensor that is part of the graph.
    static ReductionTensorSpec
        dense(int64_t uid, std::vector<int64_t> dims, std::vector<int64_t> strides)
    {
        ReductionTensorSpec tensor;
        tensor.uid = uid;
        tensor.dims = std::move(dims);
        tensor.strides = std::move(strides);
        return tensor;
    }

    int64_t uid = 0;
    std::vector<int64_t> dims;
    // nullopt leaves the strides field out of the flatbuffer.
    std::optional<std::vector<int64_t>> strides;
    bool isVirtual = false;
    bool isRuntimePassByValue = false;
    // A value baked into the graph (TensorValue::Float32Value); nullopt writes no value.
    std::optional<float> bakedValue;
    std::optional<int64_t> raggedOffsetTensorUid;
    // false leaves the tensor out of the graph, so the node's reference to `uid` dangles.
    bool inGraph = true;
};

// Configuration for a single-node ReductionAttributes graph. The defaults describe a valid graph:
// an fp32 ADD over the H and W axes of a packed NCHW tensor.
struct ReductionGraphSpec
{
    static constexpr int64_t X_UID = 1;
    static constexpr int64_t Y_UID = 2;

    // `mode` over the axes where `yDims` is 1, with packed strides on both tensors.
    static ReductionGraphSpec packed(hipdnn_flatbuffers_sdk::data_objects::ReductionMode mode,
                                     const std::vector<int64_t>& xDims,
                                     const std::vector<int64_t>& yDims,
                                     hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                     = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        ReductionGraphSpec spec;
        spec.mode = mode;
        spec.x.dims = xDims;
        spec.x.strides = hipdnn_data_sdk::utilities::generateStrides(xDims);
        spec.y.dims = yDims;
        spec.y.strides = hipdnn_data_sdk::utilities::generateStrides(yDims);
        spec.dataType = dataType;
        return spec;
    }

    // The data type of y: yDataType when set, otherwise the same as x.
    hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType() const
    {
        return yDataType.value_or(dataType);
    }

    hipdnn_flatbuffers_sdk::data_objects::ReductionMode mode
        = hipdnn_flatbuffers_sdk::data_objects::ReductionMode::ADD;
    ReductionTensorSpec x = ReductionTensorSpec::dense(X_UID, {2, 3, 4, 5}, {60, 20, 5, 1});
    ReductionTensorSpec y = ReductionTensorSpec::dense(Y_UID, {2, 3, 1, 1}, {3, 1, 1, 1});
    // The data type of x, and of y unless yDataType overrides it.
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> yDataType;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    bool isDeterministic = false;
    bool overrideShapeEnabled = false;
};

// Builds a single-node ReductionAttributes graph from `spec`; the default spec is the valid graph
// ReductionGraphSpec describes. Graph tensor uids are unique, so an in-place spec
// (y.uid == x.uid) emits the x tensor only, and the node references it twice.
inline flatbuffers::FlatBufferBuilder createReductionGraph(const ReductionGraphSpec& spec = {})
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;

    const auto addTensor
        = [&](const ReductionTensorSpec& tensor, const char* name, data_objects::DataType type) {
              if(!tensor.inGraph)
              {
                  return;
              }
              const data_objects::Float32Value bakedValue(tensor.bakedValue.value_or(0.0f));
              tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
                  builder,
                  tensor.uid,
                  name,
                  type,
                  tensor.strides.has_value() ? &tensor.strides.value() : nullptr,
                  &tensor.dims,
                  tensor.isVirtual,
                  tensor.bakedValue.has_value() ? data_objects::TensorValue::Float32Value
                                                : data_objects::TensorValue::NONE,
                  tensor.bakedValue.has_value() ? builder.CreateStruct(bakedValue).Union()
                                                : flatbuffers::Offset<void>(),
                  tensor.isRuntimePassByValue,
                  tensor.raggedOffsetTensorUid));
          };

    addTensor(spec.x, "x", spec.dataType);
    if(spec.y.uid != spec.x.uid)
    {
        addTensor(spec.y, "y", spec.outputDataType());
    }

    const auto reductionAttributes = data_objects::CreateReductionAttributes(
        builder, spec.mode, spec.x.uid, spec.y.uid, spec.isDeterministic);

    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "reduction",
                                       spec.computeDataType,
                                       data_objects::NodeAttributes::ReductionAttributes,
                                       reductionAttributes.Union())};

    const auto graph = data_objects::CreateGraphDirect(builder,
                                                       "test",
                                                       data_objects::DataType::FLOAT,
                                                       data_objects::DataType::FLOAT,
                                                       data_objects::DataType::FLOAT,
                                                       &tensorAttributes,
                                                       &nodes,
                                                       flatbuffers::nullopt,
                                                       spec.overrideShapeEnabled);
    builder.Finish(graph);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidResampleFwdGraph(std::optional<bool> generateIndex = std::nullopt,
                                hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode
                                = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL,
                                hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode
                                = hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> xDims = {1, 1, 4, 4};
    const std::vector<int64_t> xStrides = {16, 16, 4, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};
    const std::vector<int64_t> yStrides = {4, 4, 2, 1};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &xStrides, &xDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "y", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &yStrides, &yDims));
    const bool shouldGenerateIndex = generateIndex.value_or(false);
    if(shouldGenerateIndex)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                3,
                "index",
                hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                &yStrides,
                &yDims));
    }

    const std::vector<int64_t> prePadding = {0, 0};
    const std::vector<int64_t> postPadding = {0, 0};
    const std::vector<int64_t> stride = {2, 2};
    const std::vector<int64_t> window = {2, 2};
    ::flatbuffers::Optional<bool> flatbufferGenerateIndex = ::flatbuffers::nullopt;
    if(generateIndex.has_value())
    {
        flatbufferGenerateIndex = ::flatbuffers::Optional<bool>(generateIndex.value_or(false));
    }

    const auto resampleAttr
        = hipdnn_flatbuffers_sdk::data_objects::CreateResampleFwdAttributesDirect(
            builder,
            1,
            2,
            shouldGenerateIndex ? ::flatbuffers::Optional<int64_t>(3) : ::flatbuffers::nullopt,
            &prePadding,
            &postPadding,
            &stride,
            &window,
            mode,
            paddingMode,
            flatbufferGenerateIndex);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "resample_fwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleFwdAttributes,
        resampleAttr.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// A tensor of a ResampleFwdGraphSpec.
struct ResampleFwdTensorSpec
{
    // A dense, non-virtual tensor that is part of the graph.
    static ResampleFwdTensorSpec dense(int64_t uid,
                                       std::vector<int64_t> dims,
                                       std::vector<int64_t> strides,
                                       hipdnn_flatbuffers_sdk::data_objects::DataType dataType
                                       = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        ResampleFwdTensorSpec tensor;
        tensor.uid = uid;
        tensor.dims = std::move(dims);
        tensor.strides = std::move(strides);
        tensor.dataType = dataType;
        return tensor;
    }

    int64_t uid = 0;
    std::vector<int64_t> dims;
    // nullopt leaves the strides field out of the flatbuffer.
    std::optional<std::vector<int64_t>> strides;
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    bool isVirtual = false;
    bool isRuntimePassByValue = false;
    std::optional<int64_t> raggedOffsetTensorUid;
    // false leaves the tensor out of the graph, so the node's reference to `uid` dangles.
    bool inGraph = true;
};

// Configuration for a single-node ResampleFwdAttributes graph. The defaults describe a valid graph:
// fp32 max pooling of a packed NCHW 2x3x6x6 tensor with a 3x3 window, stride 2 and padding 1
// (NEG_INF_PAD) into 2x3x3x3, without an index.
struct ResampleFwdGraphSpec
{
    static constexpr int64_t X_UID = 1;
    static constexpr int64_t Y_UID = 2;
    static constexpr int64_t INDEX_UID = 3;

    // Pools `xDims` with `window`, `stride` and the same `padding` before and after every spatial
    // dimension: packed channels-first X and Y of `dataType`, Y sized by the floor-mode formula, and
    // NEG_INF_PAD for MAXPOOL or ZERO_PAD for the average modes. With `indexType`, the node
    // generates an index into a packed channels-first tensor shaped like Y.
    static ResampleFwdGraphSpec
        packed(hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode,
               const std::vector<int64_t>& xDims,
               const std::vector<int64_t>& window,
               const std::vector<int64_t>& stride,
               const std::vector<int64_t>& padding,
               hipdnn_flatbuffers_sdk::data_objects::DataType dataType
               = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
               std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> indexType
               = std::nullopt)
    {
        using hipdnn_data_sdk::utilities::generateStrides;

        std::vector<int64_t> yDims{xDims.at(0), xDims.at(1)};
        for(size_t i = 0; i + 2 < xDims.size(); ++i)
        {
            yDims.push_back((xDims[i + 2] + 2 * padding.at(i) - window.at(i)) / stride.at(i) + 1);
        }

        ResampleFwdGraphSpec spec;
        spec.mode = mode;
        spec.paddingMode = mode == hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
                               ? hipdnn_flatbuffers_sdk::data_objects::PaddingMode::NEG_INF_PAD
                               : hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD;
        spec.x = ResampleFwdTensorSpec::dense(X_UID, xDims, generateStrides(xDims), dataType);
        spec.y = ResampleFwdTensorSpec::dense(Y_UID, yDims, generateStrides(yDims), dataType);
        if(indexType.has_value())
        {
            spec.index = ResampleFwdTensorSpec::dense(
                INDEX_UID, yDims, generateStrides(yDims), indexType.value());
            spec.generateIndex = true;
        }
        spec.window = window;
        spec.stride = stride;
        spec.setPadding(padding);
        return spec;
    }

    // Gives X and Y packed channels-last strides (NHWC, NDHWC). The index keeps its strides.
    void makeChannelsLast()
    {
        using hipdnn_data_sdk::utilities::generateStrides;
        using hipdnn_data_sdk::utilities::strideOrderNhwc;
        x.strides = generateStrides(x.dims, strideOrderNhwc(x.dims.size()));
        y.strides = generateStrides(y.dims, strideOrderNhwc(y.dims.size()));
    }

    // Sets the same padding before and after every spatial dimension.
    void setPadding(const std::vector<int64_t>& padding)
    {
        prePadding = padding;
        postPadding = padding;
    }

    hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode
        = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode
        = hipdnn_flatbuffers_sdk::data_objects::PaddingMode::NEG_INF_PAD;
    ResampleFwdTensorSpec x = ResampleFwdTensorSpec::dense(X_UID, {2, 3, 6, 6}, {108, 36, 6, 1});
    ResampleFwdTensorSpec y = ResampleFwdTensorSpec::dense(Y_UID, {2, 3, 3, 3}, {27, 9, 3, 1});
    // Sets the node's index_tensor_uid; nullopt leaves it unset.
    std::optional<ResampleFwdTensorSpec> index;
    // nullopt leaves the vector out of the node.
    std::optional<std::vector<int64_t>> window = std::vector<int64_t>{3, 3};
    std::optional<std::vector<int64_t>> stride = std::vector<int64_t>{2, 2};
    std::optional<std::vector<int64_t>> prePadding = std::vector<int64_t>{1, 1};
    std::optional<std::vector<int64_t>> postPadding = std::vector<int64_t>{1, 1};
    std::optional<bool> generateIndex;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    bool overrideShapeEnabled = false;
    // Number of identical resample nodes in the graph.
    uint32_t nodeCount = 1;
};

// Builds a ResampleFwdAttributes graph from `spec`. Graph tensor uids are unique, so a tensor
// whose uid an earlier one already has is emitted once, and the node references it twice.
inline flatbuffers::FlatBufferBuilder createResampleFwdGraph(const ResampleFwdGraphSpec& spec)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;
    std::vector<int64_t> emittedUids;

    const auto addTensor = [&](const ResampleFwdTensorSpec& tensor, const char* name) {
        if(!tensor.inGraph
           || std::find(emittedUids.begin(), emittedUids.end(), tensor.uid) != emittedUids.end())
        {
            return;
        }
        emittedUids.push_back(tensor.uid);
        tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
            builder,
            tensor.uid,
            name,
            tensor.dataType,
            tensor.strides.has_value() ? &tensor.strides.value() : nullptr,
            &tensor.dims,
            tensor.isVirtual,
            data_objects::TensorValue::NONE,
            0,
            tensor.isRuntimePassByValue,
            tensor.raggedOffsetTensorUid));
    };

    addTensor(spec.x, "x");
    addTensor(spec.y, "y");
    if(spec.index.has_value())
    {
        addTensor(spec.index.value(), "index");
    }

    const auto optionalVector = [](const std::optional<std::vector<int64_t>>& values) {
        return values.has_value() ? &values.value() : nullptr;
    };
    const auto indexUid = spec.index.has_value()
                              ? ::flatbuffers::Optional<int64_t>(spec.index->uid)
                              : ::flatbuffers::Optional<int64_t>(::flatbuffers::nullopt);

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    for(uint32_t i = 0; i < spec.nodeCount; ++i)
    {
        const auto attributes
            = data_objects::CreateResampleFwdAttributesDirect(builder,
                                                              spec.x.uid,
                                                              spec.y.uid,
                                                              indexUid,
                                                              optionalVector(spec.prePadding),
                                                              optionalVector(spec.postPadding),
                                                              optionalVector(spec.stride),
                                                              optionalVector(spec.window),
                                                              spec.mode,
                                                              spec.paddingMode,
                                                              spec.generateIndex);

        const auto name = "resample_fwd_" + std::to_string(i);
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           name.c_str(),
                                           spec.computeDataType,
                                           data_objects::NodeAttributes::ResampleFwdAttributes,
                                           attributes.Union()));
    }

    const auto graph = data_objects::CreateGraphDirect(builder,
                                                       "test",
                                                       data_objects::DataType::FLOAT,
                                                       data_objects::DataType::FLOAT,
                                                       data_objects::DataType::FLOAT,
                                                       &tensorAttributes,
                                                       &nodes,
                                                       flatbuffers::nullopt,
                                                       spec.overrideShapeEnabled);
    builder.Finish(graph);
    return builder;
}

inline flatbuffers::FlatBufferBuilder
    createValidResampleBwdGraph(bool useIndex = true,
                                hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode
                                = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> dyDims = {1, 1, 2, 2};
    const std::vector<int64_t> dyStrides = {4, 4, 2, 1};
    const std::vector<int64_t> dxDims = {1, 1, 4, 4};
    const std::vector<int64_t> dxStrides = {16, 16, 4, 1};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "dy",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &dyStrides,
        &dyDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        2,
        "dx",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &dxStrides,
        &dxDims));
    ::flatbuffers::Optional<int64_t> indexTensorUid = ::flatbuffers::nullopt;
    if(useIndex)
    {
        indexTensorUid = 3;
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                *indexTensorUid,
                "index",
                hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                &dyStrides,
                &dyDims));
    }

    const std::vector<int64_t> prePadding = {0, 0};
    const std::vector<int64_t> postPadding = {0, 0};
    const std::vector<int64_t> stride = {2, 2};
    const std::vector<int64_t> window = {2, 2};

    const auto resampleAttr
        = hipdnn_flatbuffers_sdk::data_objects::CreateResampleBwdAttributesDirect(
            builder,
            1,
            2,
            indexTensorUid,
            &prePadding,
            &postPadding,
            &stride,
            &window,
            resampleMode,
            hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "resample_bwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleBwdAttributes,
        resampleAttr.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}
inline flatbuffers::FlatBufferBuilder createValidMoeGroupedMatmulGraph(
    hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode
    = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::SCATTER)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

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

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "token",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tokenStrides,
        &tokenDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        2,
        "weight",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &weightStrides,
        &weightDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "first_token_offset",
        hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
        &routingStrides,
        &routingDims));

    const bool hasTokenIndex
        = mode != hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::NONE;
    const bool hasTokenKs
        = mode == hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::SCATTER;
    if(hasTokenIndex)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                4,
                "token_index",
                hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                &indexStrides,
                &indexDims));
    }
    if(hasTokenKs)
    {
        tensorAttributes.push_back(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
                builder,
                5,
                "token_ks",
                hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                &indexStrides,
                &indexDims));
    }
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "output",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &outputStrides,
        &outputDims));

    const auto moeAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateMoeGroupedMatmulAttributes(
            builder,
            1,
            2,
            3,
            hasTokenIndex ? ::flatbuffers::Optional<int64_t>(4) : ::flatbuffers::nullopt,
            hasTokenKs ? ::flatbuffers::Optional<int64_t>(5) : ::flatbuffers::nullopt,
            6,
            mode,
            hasTokenKs ? 2 : 0);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "moe_grouped_matmul",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulAttributes,
        moeAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline flatbuffers::FlatBufferBuilder createValidMoeGroupedMatmulBwdGraph()
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> doutputDims = {1, 4, 5};
    const std::vector<int64_t> doutputStrides = {20, 5, 1};
    const std::vector<int64_t> tokenDims = {1, 4, 3};
    const std::vector<int64_t> tokenStrides = {12, 3, 1};
    const std::vector<int64_t> routingDims = {2, 1, 1};
    const std::vector<int64_t> routingStrides = {1, 1, 1};
    const std::vector<int64_t> dweightDims = {2, 3, 5};
    // cuDNN infers column-major strides for dweight: {rows * cols, 1, rows}.
    const std::vector<int64_t> dweightStrides = {15, 1, 3};

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "doutput",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &doutputStrides,
        &doutputDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        2,
        "token",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tokenStrides,
        &tokenDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "first_token_offset",
        hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
        &routingStrides,
        &routingDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "dweight",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &dweightStrides,
        &dweightDims));

    const auto moeBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateMoeGroupedMatmulBwdAttributes(
            builder, 1, 2, 3, 4);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "moe_grouped_matmul_bwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulBwdAttributes,
        moeBwdAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

inline void addLinearAttentionTensor(
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>&
        tensorAttributes,
    int64_t uid,
    const char* name,
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
    const std::vector<int64_t>& dims,
    const std::vector<int64_t>& strides)
{
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, uid, name, dataType, &strides, &dims));
}

inline flatbuffers::FlatBufferBuilder finishLinearAttentionGraph(
    flatbuffers::FlatBufferBuilder builder,
    const std::vector<
        ::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>&
        tensorAttributes,
    const char* nodeName,
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes nodeType,
    ::flatbuffers::Offset<void> attributes)
{
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        nodeName,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        nodeType,
        attributes));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

// Linear-attention test graphs share one problem: N=2 sequences of 4 tokens
// (T=8 total, cu_seqlens = [0, 4, 8]), H=2 heads, K=V=8. Every UID is
// distinct, so a converter that passes one optional UID in another's slot
// fails the JSON round trip.
//
// The JSON converters pass the 7 bools positionally. A swap of two bools is
// visible only when the swapped values differ, so each converter gets two
// graphs whose flags differ, between them, on every pair of neighbouring bool
// arguments (output_final_state, use_qk_l2norm, use_beta_sigmoid,
// allow_neg_eigval, safe_gate, batch_invariant, overwrite_initial_state).
// Each converter also sees scale both set and unset. Both graphs of a pair
// obey the cuDNN cross-field rules in gdn_attributes.fbs:
//   - state pool: gate_domain LINEAR, no safe_gate, state_indices into an
//     initial-state pool, no checkpoints.
//   - safe gate: gate_domain LOG, safe_gate with a_log and dt_bias,
//     checkpoints every 4 tokens (max(8 // 4 + 2, 1) = 4 rows), in-place
//     state update.
namespace linear_attention_test_detail
{

inline constexpr int64_t Q_UID = 1;
inline constexpr int64_t K_UID = 2;
inline constexpr int64_t V_UID = 3;
inline constexpr int64_t G_UID = 4;
inline constexpr int64_t BETA_UID = 5;
inline constexpr int64_t CU_SEQLENS_UID = 6;
inline constexpr int64_t INITIAL_STATE_UID = 7;
inline constexpr int64_t A_LOG_UID = 8;
inline constexpr int64_t DT_BIAS_UID = 9;
inline constexpr int64_t STATE_INDICES_UID = 10;
inline constexpr int64_t O_UID = 11;
inline constexpr int64_t FINAL_STATE_UID = 12;
inline constexpr int64_t STATE_CHECKPOINTS_UID = 13;

using TensorList
    = std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>;

// q, k, v, g, beta, cu_seqlens and o. g is [T, H] for GDN and per key channel,
// [T, H, K], for KDA.
inline void addRequiredTensors(flatbuffers::FlatBufferBuilder& builder,
                               TensorList& tensors,
                               bool perKeyChannelGate)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const std::vector<int64_t> seqDims = {8, 2, 8};
    const std::vector<int64_t> seqStrides = {16, 8, 1};
    const std::vector<int64_t> perHeadDims = {8, 2};
    const std::vector<int64_t> perHeadStrides = {2, 1};
    const std::vector<int64_t> cuSeqlensDims = {3};
    const std::vector<int64_t> unitStrides = {1};

    addLinearAttentionTensor(builder, tensors, Q_UID, "q", DataType::FLOAT, seqDims, seqStrides);
    addLinearAttentionTensor(builder, tensors, K_UID, "k", DataType::FLOAT, seqDims, seqStrides);
    addLinearAttentionTensor(builder, tensors, V_UID, "v", DataType::FLOAT, seqDims, seqStrides);
    addLinearAttentionTensor(builder,
                             tensors,
                             G_UID,
                             "g",
                             DataType::FLOAT,
                             perKeyChannelGate ? seqDims : perHeadDims,
                             perKeyChannelGate ? seqStrides : perHeadStrides);
    addLinearAttentionTensor(
        builder, tensors, BETA_UID, "beta", DataType::FLOAT, perHeadDims, perHeadStrides);
    addLinearAttentionTensor(builder,
                             tensors,
                             CU_SEQLENS_UID,
                             "cu_seqlens",
                             DataType::INT32,
                             cuSeqlensDims,
                             unitStrides);
    addLinearAttentionTensor(builder, tensors, O_UID, "o", DataType::FLOAT, seqDims, seqStrides);
}

// initial_state and final_state as a 3-row pool [3, H, V, K], addressed by
// state_indices [N].
inline void addStatePoolTensors(flatbuffers::FlatBufferBuilder& builder, TensorList& tensors)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const std::vector<int64_t> poolDims = {3, 2, 8, 8};
    const std::vector<int64_t> stateStrides = {128, 64, 8, 1};
    const std::vector<int64_t> sequenceDims = {2};
    const std::vector<int64_t> unitStrides = {1};

    addLinearAttentionTensor(builder,
                             tensors,
                             INITIAL_STATE_UID,
                             "initial_state",
                             DataType::FLOAT,
                             poolDims,
                             stateStrides);
    addLinearAttentionTensor(builder,
                             tensors,
                             STATE_INDICES_UID,
                             "state_indices",
                             DataType::INT32,
                             sequenceDims,
                             unitStrides);
    addLinearAttentionTensor(
        builder, tensors, FINAL_STATE_UID, "final_state", DataType::FLOAT, poolDims, stateStrides);
}

// initial_state and final_state [N, H, V, K], state_checkpoints [4, H, V, K],
// a_log [H], and dt_bias: [H] for GDN, [H, K] for KDA.
inline void addSafeGateTensors(flatbuffers::FlatBufferBuilder& builder,
                               TensorList& tensors,
                               bool perKeyChannelDtBias)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const std::vector<int64_t> stateDims = {2, 2, 8, 8};
    const std::vector<int64_t> checkpointDims = {4, 2, 8, 8};
    const std::vector<int64_t> stateStrides = {128, 64, 8, 1};
    const std::vector<int64_t> headDims = {2};
    const std::vector<int64_t> unitStrides = {1};
    const std::vector<int64_t> headKeyDims = {2, 8};
    const std::vector<int64_t> headKeyStrides = {8, 1};

    addLinearAttentionTensor(builder,
                             tensors,
                             INITIAL_STATE_UID,
                             "initial_state",
                             DataType::FLOAT,
                             stateDims,
                             stateStrides);
    addLinearAttentionTensor(
        builder, tensors, A_LOG_UID, "a_log", DataType::FLOAT, headDims, unitStrides);
    addLinearAttentionTensor(builder,
                             tensors,
                             DT_BIAS_UID,
                             "dt_bias",
                             DataType::FLOAT,
                             perKeyChannelDtBias ? headKeyDims : headDims,
                             perKeyChannelDtBias ? headKeyStrides : unitStrides);
    addLinearAttentionTensor(
        builder, tensors, FINAL_STATE_UID, "final_state", DataType::FLOAT, stateDims, stateStrides);
    addLinearAttentionTensor(builder,
                             tensors,
                             STATE_CHECKPOINTS_UID,
                             "state_checkpoints",
                             DataType::FLOAT,
                             checkpointDims,
                             stateStrides);
}

} // namespace linear_attention_test_detail

// GDN state-pool graph (see the linear-attention notes above).
// True flags: output_final_state, use_beta_sigmoid, allow_neg_eigval, batch_invariant.
inline flatbuffers::FlatBufferBuilder createValidGdnGraph()
{
    namespace detail = linear_attention_test_detail;
    flatbuffers::FlatBufferBuilder builder;
    detail::TensorList tensorAttributes;
    detail::addRequiredTensors(builder, tensorAttributes, /*perKeyChannelGate=*/false);
    detail::addStatePoolTensors(builder, tensorAttributes);

    hipdnn_flatbuffers_sdk::data_objects::GdnAttributesBuilder attrs(builder);
    attrs.add_q_tensor_uid(detail::Q_UID);
    attrs.add_k_tensor_uid(detail::K_UID);
    attrs.add_v_tensor_uid(detail::V_UID);
    attrs.add_g_tensor_uid(detail::G_UID);
    attrs.add_beta_tensor_uid(detail::BETA_UID);
    attrs.add_cu_seqlens_tensor_uid(detail::CU_SEQLENS_UID);
    attrs.add_initial_state_tensor_uid(detail::INITIAL_STATE_UID);
    attrs.add_state_indices_tensor_uid(detail::STATE_INDICES_UID);
    attrs.add_o_tensor_uid(detail::O_UID);
    attrs.add_final_state_tensor_uid(detail::FINAL_STATE_UID);
    attrs.add_scale(0.35355339f);
    attrs.add_output_final_state(true);
    attrs.add_use_qk_l2norm(false);
    attrs.add_checkpoint_every_n_tokens(0);
    attrs.add_use_beta_sigmoid(true);
    attrs.add_allow_neg_eigval(true);
    attrs.add_safe_gate(false);
    attrs.add_gate_domain(hipdnn_flatbuffers_sdk::data_objects::GateDomain::LINEAR);
    attrs.add_batch_invariant(true);
    attrs.add_overwrite_initial_state(false);
    const auto gdnAttributes = attrs.Finish();

    return finishLinearAttentionGraph(
        std::move(builder),
        tensorAttributes,
        "gdn",
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::GdnAttributes,
        gdnAttributes.Union());
}

// GDN safe-gate graph (see the linear-attention notes above); scale is left at
// its default. True flags: output_final_state, use_qk_l2norm, use_beta_sigmoid,
// safe_gate, overwrite_initial_state.
inline flatbuffers::FlatBufferBuilder createValidGdnSafeGateGraph()
{
    namespace detail = linear_attention_test_detail;
    flatbuffers::FlatBufferBuilder builder;
    detail::TensorList tensorAttributes;
    detail::addRequiredTensors(builder, tensorAttributes, /*perKeyChannelGate=*/false);
    detail::addSafeGateTensors(builder, tensorAttributes, /*perKeyChannelDtBias=*/false);

    hipdnn_flatbuffers_sdk::data_objects::GdnAttributesBuilder attrs(builder);
    attrs.add_q_tensor_uid(detail::Q_UID);
    attrs.add_k_tensor_uid(detail::K_UID);
    attrs.add_v_tensor_uid(detail::V_UID);
    attrs.add_g_tensor_uid(detail::G_UID);
    attrs.add_beta_tensor_uid(detail::BETA_UID);
    attrs.add_cu_seqlens_tensor_uid(detail::CU_SEQLENS_UID);
    attrs.add_initial_state_tensor_uid(detail::INITIAL_STATE_UID);
    attrs.add_a_log_tensor_uid(detail::A_LOG_UID);
    attrs.add_dt_bias_tensor_uid(detail::DT_BIAS_UID);
    attrs.add_o_tensor_uid(detail::O_UID);
    attrs.add_final_state_tensor_uid(detail::FINAL_STATE_UID);
    attrs.add_state_checkpoints_tensor_uid(detail::STATE_CHECKPOINTS_UID);
    attrs.add_output_final_state(true);
    attrs.add_use_qk_l2norm(true);
    attrs.add_checkpoint_every_n_tokens(4);
    attrs.add_use_beta_sigmoid(true);
    attrs.add_allow_neg_eigval(false);
    attrs.add_safe_gate(true);
    attrs.add_gate_domain(hipdnn_flatbuffers_sdk::data_objects::GateDomain::LOG);
    attrs.add_batch_invariant(false);
    attrs.add_overwrite_initial_state(true);
    const auto gdnAttributes = attrs.Finish();

    return finishLinearAttentionGraph(
        std::move(builder),
        tensorAttributes,
        "gdn",
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::GdnAttributes,
        gdnAttributes.Union());
}

// KDA safe-gate graph (see the linear-attention notes above), with an
// explicit scale and gate_lower_bound. True flags, which alternate with the
// false ones: output_final_state, use_beta_sigmoid, safe_gate,
// overwrite_initial_state.
inline flatbuffers::FlatBufferBuilder createValidKdaGraph()
{
    namespace detail = linear_attention_test_detail;
    flatbuffers::FlatBufferBuilder builder;
    detail::TensorList tensorAttributes;
    detail::addRequiredTensors(builder, tensorAttributes, /*perKeyChannelGate=*/true);
    detail::addSafeGateTensors(builder, tensorAttributes, /*perKeyChannelDtBias=*/true);

    hipdnn_flatbuffers_sdk::data_objects::KdaAttributesBuilder attrs(builder);
    attrs.add_q_tensor_uid(detail::Q_UID);
    attrs.add_k_tensor_uid(detail::K_UID);
    attrs.add_v_tensor_uid(detail::V_UID);
    attrs.add_g_tensor_uid(detail::G_UID);
    attrs.add_beta_tensor_uid(detail::BETA_UID);
    attrs.add_cu_seqlens_tensor_uid(detail::CU_SEQLENS_UID);
    attrs.add_initial_state_tensor_uid(detail::INITIAL_STATE_UID);
    attrs.add_a_log_tensor_uid(detail::A_LOG_UID);
    attrs.add_dt_bias_tensor_uid(detail::DT_BIAS_UID);
    attrs.add_o_tensor_uid(detail::O_UID);
    attrs.add_final_state_tensor_uid(detail::FINAL_STATE_UID);
    attrs.add_state_checkpoints_tensor_uid(detail::STATE_CHECKPOINTS_UID);
    attrs.add_scale(0.35355339f);
    attrs.add_output_final_state(true);
    attrs.add_use_qk_l2norm(false);
    attrs.add_checkpoint_every_n_tokens(4);
    attrs.add_use_beta_sigmoid(true);
    attrs.add_allow_neg_eigval(false);
    attrs.add_safe_gate(true);
    attrs.add_gate_domain(hipdnn_flatbuffers_sdk::data_objects::GateDomain::LOG);
    attrs.add_gate_lower_bound(-5.0f);
    attrs.add_batch_invariant(false);
    attrs.add_overwrite_initial_state(true);
    const auto kdaAttributes = attrs.Finish();

    return finishLinearAttentionGraph(
        std::move(builder),
        tensorAttributes,
        "kda",
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::KdaAttributes,
        kdaAttributes.Union());
}

// KDA state-pool graph (see the linear-attention notes above); scale and
// gate_lower_bound are left at their defaults. True flags: output_final_state,
// use_beta_sigmoid, allow_neg_eigval, batch_invariant.
inline flatbuffers::FlatBufferBuilder createValidKdaStatePoolGraph()
{
    namespace detail = linear_attention_test_detail;
    flatbuffers::FlatBufferBuilder builder;
    detail::TensorList tensorAttributes;
    detail::addRequiredTensors(builder, tensorAttributes, /*perKeyChannelGate=*/true);
    detail::addStatePoolTensors(builder, tensorAttributes);

    hipdnn_flatbuffers_sdk::data_objects::KdaAttributesBuilder attrs(builder);
    attrs.add_q_tensor_uid(detail::Q_UID);
    attrs.add_k_tensor_uid(detail::K_UID);
    attrs.add_v_tensor_uid(detail::V_UID);
    attrs.add_g_tensor_uid(detail::G_UID);
    attrs.add_beta_tensor_uid(detail::BETA_UID);
    attrs.add_cu_seqlens_tensor_uid(detail::CU_SEQLENS_UID);
    attrs.add_initial_state_tensor_uid(detail::INITIAL_STATE_UID);
    attrs.add_state_indices_tensor_uid(detail::STATE_INDICES_UID);
    attrs.add_o_tensor_uid(detail::O_UID);
    attrs.add_final_state_tensor_uid(detail::FINAL_STATE_UID);
    attrs.add_output_final_state(true);
    attrs.add_use_qk_l2norm(false);
    attrs.add_checkpoint_every_n_tokens(0);
    attrs.add_use_beta_sigmoid(true);
    attrs.add_allow_neg_eigval(true);
    attrs.add_safe_gate(false);
    attrs.add_gate_domain(hipdnn_flatbuffers_sdk::data_objects::GateDomain::LINEAR);
    attrs.add_batch_invariant(true);
    attrs.add_overwrite_initial_state(false);
    const auto kdaAttributes = attrs.Finish();

    return finishLinearAttentionGraph(
        std::move(builder),
        tensorAttributes,
        "kda",
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::KdaAttributes,
        kdaAttributes.Union());
}

inline flatbuffers::FlatBufferBuilder createValidEngineConfig(int64_t configId)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto engineConfigOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(builder, configId);
    builder.Finish(engineConfigOffset);
    return builder;
}

}
