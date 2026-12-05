// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_variance_ext_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/// @file BatchnormAotTestGraphs.hpp
/// hipDNN batchnorm graphs (every node type, layout, dtype and optional operand) built as the
/// batchnorm AOT engines' matchers read them, wrapped as a GraphFixture. Shared by the matcher
/// suite and the model-binding census; host-only.
namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test::graphs
{

using hip_kernel_provider::kernel_ingestor_engine::testing::gfx950Properties;
using hip_kernel_provider::kernel_ingestor_engine::testing::GraphFixture;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace bn = hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot;

/// Uids of the operands a test graph holds.
enum Uid : int64_t
{
    X = 1,
    Y = 2, // Y, or dY for backward
    SCALE = 3,
    BIAS = 4,
    MEAN = 5, // inference mean, or the saved / backward mean
    STAT = 6, // inference variance / inverse std, or the saved / backward inverse std
    EPS = 7,
    PREV_MEAN = 8,
    PREV_VAR = 9,
    MOMENTUM = 10,
    NEXT_MEAN = 11,
    NEXT_VAR = 12,
    DX = 13,
    DSCALE = 14,
    DBIAS = 15,
};

struct TensorDef
{
    int64_t uid = 0;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    data_objects::DataType dtype = data_objects::DataType::FLOAT;
    bool isVirtual = false;
    /// A pass-by-value scalar holding this value.
    std::optional<double> value;
    bool runtimeScalar = false;
    /// The declared byte alignment (graph schema 1.3.0).
    int64_t alignment = 16;
    /// The uid of a ragged offset tensor (graph schema 1.3.0).
    std::optional<int64_t> raggedOffsetUid;
};

/// Packed strides of @p dims in channel-first or channel-last order.
inline std::vector<int64_t> packedStrides(const std::vector<int64_t>& dims, bn::Layout layout)
{
    std::vector<size_t> order{0};
    if(layout == bn::Layout::NCHW)
    {
        order.push_back(1);
    }
    for(size_t axis = 2; axis < dims.size(); ++axis)
    {
        order.push_back(axis);
    }
    if(layout == bn::Layout::NHWC)
    {
        order.push_back(1);
    }
    std::vector<int64_t> strides(dims.size());
    int64_t stride = 1;
    for(auto it = order.rbegin(); it != order.rend(); ++it)
    {
        strides[*it] = stride;
        stride *= dims[*it];
    }
    return strides;
}

inline data_objects::DataType graphDtype(bn::Dtype dtype)
{
    if(dtype == bn::Dtype::FP16)
    {
        return data_objects::DataType::HALF;
    }
    return dtype == bn::Dtype::BF16 ? data_objects::DataType::BFLOAT16
                                    : data_objects::DataType::FLOAT;
}

/// One batchnorm node and its tensors, editable before it is built.
struct BnGraph
{
    bn::Op op = bn::Op::INFER;
    bn::StatForm statForm = bn::StatForm::VAR_EPS;
    std::map<int64_t, TensorDef> tensors;
    /// fwd_train / bwd optional operands present.
    bool running = false;
    bool savedMean = false;
    bool savedInv = false;
    std::vector<int64_t> peerStats;
    data_objects::DataType compute = data_objects::DataType::FLOAT;
    unsigned int nodeCount = 1;
    /// The graph-level opt-in for execute-time override shapes.
    bool overrideShape = false;
    /// Uid overrides for a node field (a duplicate binding, say).
    std::map<std::string, int64_t> fieldUids;

    int64_t uid(const std::string& field, int64_t fallback) const
    {
        const auto it = fieldUids.find(field);
        return it == fieldUids.end() ? fallback : it->second;
    }
};

/// The graph of @p problem: X of @p dims (default (n, c, h, w)), every per-channel operand
/// [1, C, 1, ...] f32, the scalars pass-by-value.
inline BnGraph graphOf(const bn::Problem& problem, std::vector<int64_t> dims = {})
{
    if(dims.empty())
    {
        dims = {problem.n, problem.c, problem.h, problem.w};
    }
    BnGraph graph;
    graph.op = problem.op;
    graph.statForm = problem.statForm;
    const auto x = graphDtype(problem.dtype);
    const auto out = problem.outDtype == bn::OutDtype::FP32 ? data_objects::DataType::FLOAT : x;
    const auto activation = [&](int64_t uid, data_objects::DataType dtype) {
        graph.tensors[uid] = TensorDef{uid,
                                       dims,
                                       packedStrides(dims, problem.layout),
                                       dtype,
                                       false,
                                       std::nullopt,
                                       false,
                                       16,
                                       std::nullopt};
    };
    std::vector<int64_t> channelDims(dims.size(), 1);
    channelDims[1] = dims[1];
    const auto channel = [&](int64_t uid) {
        graph.tensors[uid] = TensorDef{uid,
                                       channelDims,
                                       packedStrides(channelDims, bn::Layout::NCHW),
                                       data_objects::DataType::FLOAT,
                                       false,
                                       std::nullopt,
                                       false,
                                       16,
                                       std::nullopt};
    };
    const auto scalar = [&](int64_t uid, double value) {
        graph.tensors[uid] = TensorDef{
            uid, {1}, {1}, data_objects::DataType::FLOAT, false, value, false, 16, std::nullopt};
    };
    activation(X, x);
    activation(Y, out);
    channel(SCALE);
    switch(problem.op)
    {
    case bn::Op::INFER:
        channel(BIAS);
        channel(MEAN);
        channel(STAT);
        if(problem.statForm == bn::StatForm::VAR_EPS)
        {
            scalar(EPS, 1e-5);
        }
        break;
    case bn::Op::FWD_TRAIN:
        channel(BIAS);
        scalar(EPS, 1e-5);
        graph.running = problem.running;
        if(problem.running)
        {
            channel(PREV_MEAN);
            channel(PREV_VAR);
            channel(NEXT_MEAN);
            channel(NEXT_VAR);
            scalar(MOMENTUM, 0.1);
        }
        graph.savedMean = graph.savedInv = problem.saved;
        if(problem.saved)
        {
            channel(MEAN);
            channel(STAT);
        }
        break;
    case bn::Op::BWD:
    default:
        activation(DX, x);
        channel(DSCALE);
        channel(DBIAS);
        graph.savedMean = graph.savedInv = problem.saved;
        if(problem.saved)
        {
            channel(MEAN);
            channel(STAT);
        }
        break;
    }
    return graph;
}

inline flatbuffers::FlatBufferBuilder build(const BnGraph& graph)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(const auto& [uid, tensor] : graph.tensors)
    {
        auto valueType = data_objects::TensorValue::NONE;
        flatbuffers::Offset<void> value = 0;
        if(tensor.value && !tensor.runtimeScalar)
        {
            const data_objects::Float32Value host(static_cast<float>(*tensor.value));
            valueType = data_objects::TensorValue::Float32Value;
            value = builder.CreateStruct(host).Union();
        }
        tensors.push_back(data_objects::CreateTensorAttributesDirect(builder,
                                                                     uid,
                                                                     "t",
                                                                     tensor.dtype,
                                                                     &tensor.strides,
                                                                     &tensor.dims,
                                                                     tensor.isVirtual,
                                                                     valueType,
                                                                     value,
                                                                     tensor.runtimeScalar,
                                                                     tensor.raggedOffsetUid,
                                                                     tensor.alignment));
    }
    const auto opt = [&graph](bool present, const std::string& field, int64_t uid) {
        return present ? flatbuffers::Optional<int64_t>(graph.uid(field, uid))
                       : flatbuffers::nullopt;
    };
    flatbuffers::Offset<void> attributes;
    auto type = data_objects::NodeAttributes::BatchnormInferenceAttributes;
    switch(graph.op)
    {
    case bn::Op::INFER:
        if(graph.statForm == bn::StatForm::INV_VAR)
        {
            attributes = data_objects::CreateBatchnormInferenceAttributes(builder,
                                                                          graph.uid("x", X),
                                                                          graph.uid("mean", MEAN),
                                                                          graph.uid("stat", STAT),
                                                                          graph.uid("scale", SCALE),
                                                                          graph.uid("bias", BIAS),
                                                                          graph.uid("y", Y))
                             .Union();
        }
        else
        {
            type = data_objects::NodeAttributes::BatchnormInferenceAttributesVarianceExt;
            attributes = data_objects::CreateBatchnormInferenceAttributesVarianceExt(
                             builder,
                             graph.uid("x", X),
                             graph.uid("mean", MEAN),
                             graph.uid("stat", STAT),
                             graph.uid("scale", SCALE),
                             graph.uid("bias", BIAS),
                             graph.uid("y", Y),
                             graph.uid("eps", EPS))
                             .Union();
        }
        break;
    case bn::Op::FWD_TRAIN:
        type = data_objects::NodeAttributes::BatchnormAttributes;
        attributes = data_objects::CreateBatchnormAttributesDirect(
                         builder,
                         graph.uid("x", X),
                         graph.uid("scale", SCALE),
                         graph.uid("bias", BIAS),
                         graph.uid("eps", EPS),
                         &graph.peerStats,
                         opt(graph.running, "prev_mean", PREV_MEAN),
                         opt(graph.running, "prev_var", PREV_VAR),
                         opt(graph.running, "momentum", MOMENTUM),
                         graph.uid("y", Y),
                         opt(graph.savedMean, "mean", MEAN),
                         opt(graph.savedInv, "stat", STAT),
                         opt(graph.running, "next_mean", NEXT_MEAN),
                         opt(graph.running, "next_var", NEXT_VAR))
                         .Union();
        break;
    case bn::Op::BWD:
    default:
        type = data_objects::NodeAttributes::BatchnormBackwardAttributes;
        attributes = data_objects::CreateBatchnormBackwardAttributesDirect(
                         builder,
                         graph.uid("dy", Y),
                         graph.uid("x", X),
                         opt(graph.savedMean, "mean", MEAN),
                         opt(graph.savedInv, "stat", STAT),
                         graph.uid("scale", SCALE),
                         &graph.peerStats,
                         graph.uid("dx", DX),
                         graph.uid("dscale", DSCALE),
                         graph.uid("dbias", DBIAS))
                         .Union();
        break;
    }
    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.reserve(graph.nodeCount);
    for(unsigned int i = 0; i < graph.nodeCount; ++i)
    {
        nodes.push_back(
            data_objects::CreateNodeDirect(builder, "batchnorm", graph.compute, type, attributes));
    }
    const auto name = builder.CreateString("gfx950_batchnorm_test");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    graphBuilder.add_is_override_shape_enabled(graph.overrideShape);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

inline GraphFixture fixtureOf(const BnGraph& graph,
                              DeviceProperties properties = gfx950Properties())
{
    return GraphFixture(build(graph), std::move(properties));
}

inline bn::Problem problem(bn::Op op,
                           bn::Layout layout = bn::Layout::NCHW,
                           bn::Dtype dtype = bn::Dtype::FP16,
                           bn::OutDtype out = bn::OutDtype::SAME)
{
    bn::Problem p;
    p.op = op;
    p.layout = layout;
    p.n = 8;
    p.c = 64;
    p.h = 14;
    p.w = 14;
    p.dtype = dtype;
    p.outDtype = out;
    p.running = op == bn::Op::FWD_TRAIN;
    p.saved = op != bn::Op::INFER;
    return p;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test::graphs
