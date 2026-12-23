// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

// One-node dense SDPA forward and backward graphs whose Q/K/V/O/mask/sink (and
// dO/dQ/dK/dV/dBias/dSink) data types are the caller's, for the data-type rule and parity tests
// of the CPU and GPU references. The shapes are small and valid: Q, K, V and O are [1, 2, 4, 8],
// the additive mask [1, 1, 4, 4], the sink [1, 2, 1, 1]. A forward graph with fp8 Q/K/V carries
// the three scalar FLOAT descales the references require.
namespace hipdnn_test_sdk::utilities::sdpa_type_test
{

enum Uid : int64_t
{
    Q = 1,
    K = 2,
    V = 3,
    O = 4,
    MASK = 5,
    STATS = 6,
    DESCALE_Q = 20,
    DESCALE_K = 21,
    DESCALE_V = 22,
    DO = 7,
    DQ = 8,
    DK = 9,
    DV = 10,
    DBIAS = 11,
    SINK = 12,
    DSINK = 13,
};

inline const std::vector<int64_t>& attentionDims()
{
    static const std::vector<int64_t> s_dims = {1, 2, 4, 8};
    return s_dims;
}

inline const std::vector<int64_t>& maskDims()
{
    static const std::vector<int64_t> s_dims = {1, 1, 4, 4};
    return s_dims;
}

inline const std::vector<int64_t>& statsDims()
{
    static const std::vector<int64_t> s_dims = {1, 2, 4, 1};
    return s_dims;
}

inline const std::vector<int64_t>& sinkDims()
{
    static const std::vector<int64_t> s_dims = {1, 2, 1, 1};
    return s_dims;
}

/// A dense SDPA forward graph with the given data types (reference_rules::SdpaFwdDataTypes: q = k
/// = v are the same type in every accepted combination, but the graph takes each as given). The
/// node and graph carry types.compute. `withStats` adds the FLOAT LSE output [1, 2, 4, 1] (uid
/// STATS); `scale` bakes an attention scale into the node.
inline flatbuffers::FlatBufferBuilder makeSdpaFwdTypeGraph(
    const reference_rules::SdpaFwdDataTypes& types, bool withStats = false, float scale = 0.35F)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_data_sdk::utilities::generateStrides;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto add
        = [&](int64_t uid, const char* name, DataType type, const std::vector<int64_t>& dims) {
              const auto strides = generateStrides(dims);
              tensors.push_back(
                  CreateTensorAttributesDirect(builder, uid, name, type, &strides, &dims));
          };
    add(Q, "Q", types.q, attentionDims());
    add(K, "K", types.k, attentionDims());
    add(V, "V", types.v, attentionDims());
    add(O, "O", types.o, attentionDims());

    SdpaAttributesT attrs;
    attrs.q_tensor_uid = Q;
    attrs.k_tensor_uid = K;
    attrs.v_tensor_uid = V;
    attrs.o_tensor_uid = O;
    attrs.attn_scale_value = scale;
    if(types.mask != DataType::UNSET)
    {
        add(MASK, "Mask", types.mask, maskDims());
        attrs.attn_mask_tensor_uid = MASK;
    }
    if(types.sink != DataType::UNSET)
    {
        add(SINK, "Sink", types.sink, sinkDims());
        attrs.sink_token_tensor_uid = SINK;
    }
    if(withStats)
    {
        add(STATS, "Stats", DataType::FLOAT, statsDims());
        attrs.stats_tensor_uid = STATS;
    }
    if(reference_rules::isFp8StorageType(types.q))
    {
        add(DESCALE_Q, "DescaleQ", DataType::FLOAT, {1});
        add(DESCALE_K, "DescaleK", DataType::FLOAT, {1});
        add(DESCALE_V, "DescaleV", DataType::FLOAT, {1});
        attrs.descale_q_tensor_uid = DESCALE_Q;
        attrs.descale_k_tensor_uid = DESCALE_K;
        attrs.descale_v_tensor_uid = DESCALE_V;
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_fwd_types",
                                     types.compute,
                                     NodeAttributes::SdpaAttributes,
                                     CreateSdpaAttributes(builder, &attrs).Union()));
    builder.Finish(CreateGraphDirect(
        builder, "SdpaFwdTypeGraph", types.q, types.o, types.compute, &tensors, &nodes));
    return builder;
}

/// A dense SDPA backward graph with the given data types. The forward LSE input (uid STATS) is
/// FLOAT [1, 2, 4, 1]. The mask has uid MASK, dBias DBIAS (both [1, 1, 4, 4]), the sink SINK and
/// its gradient DSINK (both [1, 2, 1, 1]) when their types are set.
inline flatbuffers::FlatBufferBuilder
    makeSdpaBwdTypeGraph(const reference_rules::SdpaBwdDataTypes& types, float scale = 0.35F)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_data_sdk::utilities::generateStrides;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto add
        = [&](int64_t uid, const char* name, DataType type, const std::vector<int64_t>& dims) {
              const auto strides = generateStrides(dims);
              tensors.push_back(
                  CreateTensorAttributesDirect(builder, uid, name, type, &strides, &dims));
          };
    add(Q, "Q", types.q, attentionDims());
    add(K, "K", types.k, attentionDims());
    add(V, "V", types.v, attentionDims());
    add(O, "O", types.o, attentionDims());
    add(DO, "dO", types.dO, attentionDims());
    add(STATS, "Stats", DataType::FLOAT, statsDims());
    add(DQ, "dQ", types.dQ, attentionDims());
    add(DK, "dK", types.dK, attentionDims());
    add(DV, "dV", types.dV, attentionDims());

    SdpaBackwardAttributesT attrs;
    attrs.q_tensor_uid = Q;
    attrs.k_tensor_uid = K;
    attrs.v_tensor_uid = V;
    attrs.o_tensor_uid = O;
    attrs.do_tensor_uid = DO;
    attrs.stats_tensor_uid = STATS;
    attrs.dq_tensor_uid = DQ;
    attrs.dk_tensor_uid = DK;
    attrs.dv_tensor_uid = DV;
    attrs.attn_scale_value = scale;
    if(types.mask != DataType::UNSET)
    {
        add(MASK, "Mask", types.mask, maskDims());
        attrs.attn_mask_tensor_uid = MASK;
    }
    if(types.dBias != DataType::UNSET)
    {
        add(DBIAS, "dBias", types.dBias, maskDims());
        attrs.dbias_tensor_uid = DBIAS;
    }
    if(types.sink != DataType::UNSET)
    {
        add(SINK, "Sink", types.sink, sinkDims());
        attrs.sink_token_tensor_uid = SINK;
    }
    if(types.dSink != DataType::UNSET)
    {
        add(DSINK, "dSink", types.dSink, sinkDims());
        attrs.dsink_token_tensor_uid = DSINK;
    }

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_bwd_types",
                                     types.compute,
                                     NodeAttributes::SdpaBackwardAttributes,
                                     CreateSdpaBackwardAttributes(builder, &attrs).Union()));
    builder.Finish(CreateGraphDirect(
        builder, "SdpaBwdTypeGraph", types.q, types.dQ, types.compute, &tensors, &nodes));
    return builder;
}

} // namespace hipdnn_test_sdk::utilities::sdpa_type_test
