// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

namespace hipdnn_integration_tests::testing_support
{

using namespace hipdnn_flatbuffers_sdk::data_objects;

// Dims: Q/O/dO/dQ [1, H, Sq, 8]; K/V/dK/dV [1, H, Skv, 8] (H = 2, Sq = 5, Skv = 9 by default);
// stats FLOAT [1, 2, 5] (rank 3, as in the checked-in bundles); bias / dBias [Sq, Skv]. UIDs: Q=1
// K=2 V=3 O=4 dO=5 Stats=6 dQ=7 dK=8 dV=9 Bias=10 dBias=11 DropoutMask=12 DropoutScale=13
// DropoutScaleInv=14 SeqLenQ=15 SeqLenKv=16 Scale=17 Seed=18 Offset=19 Sink=20 dSink=21
// RngDump=22. The second node of extraNode uses the UIDs 21 to 29 in the same order as Q to dV,
// so extraNode does not combine with dSink or rngDump.
struct RawBwdSpec
{
    DataType io = DataType::BFLOAT16;
    int64_t heads = 2;
    int64_t seqQ = 5;
    int64_t seqKv = 9;
    DataType statsType = DataType::FLOAT;
    std::vector<int64_t> statsDims = {1, 2, 5};
    bool bias = true;
    // Bias dtype; defaults to io.
    std::optional<DataType> biasType;
    bool dBias = true;
    // dBias dtype and dims; default to the bias's.
    std::optional<DataType> dBiasType;
    std::optional<std::vector<int64_t>> dBiasDims;
    bool alibi = false;
    // TOP_LEFT instead of BOTTOM_RIGHT alignment (right bound 0 either way).
    bool topLeft = false;
    std::optional<float> dropout;
    // INT64 one-element seed and offset tensors named by the node.
    bool seedAndOffset = false;
    // Explicit dropout: FLOAT mask [1, H, Sq, Skv] and a one-element FLOAT dropout_scale.
    bool dropoutMask = false;
    std::optional<std::vector<int64_t>> dropoutScaleInvDims;
    DataType dropoutScaleInvType = DataType::FLOAT;
    bool paddingMask = false;
    // Dims of both INT32 seq_len tensors; absent means no seq_len tensors.
    std::optional<std::vector<int64_t>> seqLenDims;
    // Runtime scale tensor, which replaces attn_scale_value.
    std::optional<std::vector<int64_t>> scaleDims;
    DataType scaleType = DataType::FLOAT;
    // Attention sink [1, H, 1, 1] (FLOAT or the io dtype) and its gradient (the sink's dtype).
    std::optional<DataType> sinkType;
    std::optional<std::vector<int64_t>> sinkDims;
    bool dSink = false;
    std::optional<DataType> dSinkType;
    // Philox seed, offset and an rng_dump output FLOAT [1, H, Sq, Skv] (with `dropout` set).
    bool rngDump = false;
    // cuDNN set_deterministic_algorithm and set_max_total_seq_len_q (the packed Q span).
    bool deterministic = false;
    std::optional<int64_t> maxTotalSeqLenQ;
    // dQ gets UID 9 and dV gets UID 7, so the order of the output UIDs is not the order of the
    // gradients.
    bool shuffledOutputUids = false;
    // No tensor has a name.
    bool unnamedTensors = false;
    // A second SDPA backward node with its own tensors, all of type io.
    bool extraNode = false;
};

inline flatbuffers::FlatBufferBuilder makeRawSdpaBwdGraph(const RawBwdSpec& spec)
{
    const std::vector<int64_t> qDims = {1, spec.heads, spec.seqQ, 8};
    const std::vector<int64_t> kDims = {1, spec.heads, spec.seqKv, 8};
    const std::vector<int64_t> biasDims = {spec.seqQ, spec.seqKv};
    const auto qStrides = hipdnn_data_sdk::utilities::generateStrides(qDims);
    const auto kStrides = hipdnn_data_sdk::utilities::generateStrides(kDims);
    const auto statsStrides = hipdnn_data_sdk::utilities::generateStrides(spec.statsDims);
    const auto biasStrides = hipdnn_data_sdk::utilities::generateStrides(biasDims);
    const auto biasType = spec.biasType.value_or(spec.io);
    const auto dBiasDims = spec.dBiasDims.value_or(biasDims);
    const auto dBiasStrides = hipdnn_data_sdk::utilities::generateStrides(dBiasDims);
    const std::vector<int64_t> dropoutMaskDims = {1, spec.heads, spec.seqQ, spec.seqKv};
    const auto dropoutMaskStrides = hipdnn_data_sdk::utilities::generateStrides(dropoutMaskDims);
    const std::vector<int64_t> oneDims = {1};
    const std::vector<int64_t> oneStrides = {1};
    const auto scaleInvDims = spec.dropoutScaleInvDims.value_or(oneDims);
    const auto scaleInvStrides = hipdnn_data_sdk::utilities::generateStrides(scaleInvDims);
    const auto seqLenDims = spec.seqLenDims.value_or(oneDims);
    const auto seqLenStrides = hipdnn_data_sdk::utilities::generateStrides(seqLenDims);
    const auto scaleDims = spec.scaleDims.value_or(oneDims);
    const auto scaleStrides = hipdnn_data_sdk::utilities::generateStrides(scaleDims);
    const auto sinkLikeDims = spec.sinkDims.value_or(std::vector<int64_t>{1, spec.heads, 1, 1});
    const auto sinkLikeStrides = hipdnn_data_sdk::utilities::generateStrides(sinkLikeDims);
    const int64_t dqUid = spec.shuffledOutputUids ? 9 : 7;
    const int64_t dvUid = spec.shuffledOutputUids ? 7 : 9;

    SdpaBackwardAttributesT attrs;
    attrs.q_tensor_uid = 1;
    attrs.k_tensor_uid = 2;
    attrs.v_tensor_uid = 3;
    attrs.o_tensor_uid = 4;
    attrs.do_tensor_uid = 5;
    attrs.stats_tensor_uid = 6;
    attrs.dq_tensor_uid = dqUid;
    attrs.dk_tensor_uid = 8;
    attrs.dv_tensor_uid = dvUid;
    if(!spec.scaleDims.has_value())
    {
        attrs.attn_scale_value = 0.35F;
    }
    attrs.right_bound = 0;
    attrs.diagonal_alignment
        = spec.topLeft ? DiagonalAlignment::TOP_LEFT : DiagonalAlignment::BOTTOM_RIGHT;
    attrs.alibi_mask = spec.alibi;
    attrs.dropout_probability = spec.dropout;
    attrs.padding_mask = spec.paddingMask;
    attrs.is_deterministic_algorithm = spec.deterministic;
    attrs.max_total_seq_len_q = spec.maxTotalSeqLenQ;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto add = [&](int64_t uid,
                         const char* name,
                         DataType type,
                         const std::vector<int64_t>& strides,
                         const std::vector<int64_t>& dims) {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, uid, spec.unnamedTensors ? nullptr : name, type, &strides, &dims));
    };
    add(1, "Q", spec.io, qStrides, qDims);
    add(2, "K", spec.io, kStrides, kDims);
    add(3, "V", spec.io, kStrides, kDims);
    add(4, "O", spec.io, qStrides, qDims);
    add(5, "dO", spec.io, qStrides, qDims);
    add(6, "Stats", spec.statsType, statsStrides, spec.statsDims);
    add(dqUid, "dQ", spec.io, qStrides, qDims);
    add(8, "dK", spec.io, kStrides, kDims);
    add(dvUid, "dV", spec.io, kStrides, kDims);
    if(spec.bias)
    {
        attrs.attn_mask_tensor_uid = 10;
        add(10, "Bias", biasType, biasStrides, biasDims);
    }
    if(spec.dBias)
    {
        attrs.dbias_tensor_uid = 11;
        add(11, "dBias", spec.dBiasType.value_or(biasType), dBiasStrides, dBiasDims);
    }
    if(spec.dropoutMask)
    {
        attrs.dropout_mask_tensor_uid = 12;
        attrs.dropout_scale_tensor_uid = 13;
        add(12, "DropoutMask", DataType::FLOAT, dropoutMaskStrides, dropoutMaskDims);
        add(13, "DropoutScale", DataType::FLOAT, oneStrides, oneDims);
    }
    if(spec.dropoutScaleInvDims.has_value())
    {
        attrs.dropout_scale_inv_tensor_uid = 14;
        add(14, "DropoutScaleInv", spec.dropoutScaleInvType, scaleInvStrides, scaleInvDims);
    }
    if(spec.seqLenDims.has_value())
    {
        attrs.seq_len_q_tensor_uid = 15;
        attrs.seq_len_kv_tensor_uid = 16;
        add(15, "SeqLenQ", DataType::INT32, seqLenStrides, seqLenDims);
        add(16, "SeqLenKv", DataType::INT32, seqLenStrides, seqLenDims);
    }
    if(spec.scaleDims.has_value())
    {
        attrs.scale_tensor_uid = 17;
        add(17, "Scale", spec.scaleType, scaleStrides, scaleDims);
    }
    if(spec.seedAndOffset)
    {
        attrs.seed_tensor_uid = 18;
        attrs.offset_tensor_uid = 19;
        add(18, "Seed", DataType::INT64, oneStrides, oneDims);
        add(19, "Offset", DataType::INT64, oneStrides, oneDims);
    }
    if(spec.sinkType.has_value())
    {
        attrs.sink_token_tensor_uid = 20;
        add(20, "Sink", *spec.sinkType, sinkLikeStrides, sinkLikeDims);
    }
    if(spec.dSink)
    {
        attrs.dsink_token_tensor_uid = 21;
        add(21,
            "dSink",
            spec.dSinkType.value_or(spec.sinkType.value_or(DataType::FLOAT)),
            sinkLikeStrides,
            sinkLikeDims);
    }
    if(spec.rngDump)
    {
        if(!spec.seedAndOffset)
        {
            attrs.seed_tensor_uid = 18;
            attrs.offset_tensor_uid = 19;
            add(18, "Seed", DataType::INT64, oneStrides, oneDims);
            add(19, "Offset", DataType::INT64, oneStrides, oneDims);
        }
        attrs.rng_dump_tensor_uid = 22;
        add(22, "RngDump", DataType::FLOAT, dropoutMaskStrides, dropoutMaskDims);
    }

    const auto sdpaAttrs = CreateSdpaBackwardAttributes(builder, &attrs);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "sdpa_bwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::SdpaBackwardAttributes,
                                     sdpaAttrs.Union()));
    if(spec.extraNode)
    {
        SdpaBackwardAttributesT extra;
        extra.q_tensor_uid = 21;
        extra.k_tensor_uid = 22;
        extra.v_tensor_uid = 23;
        extra.o_tensor_uid = 24;
        extra.do_tensor_uid = 25;
        extra.stats_tensor_uid = 26;
        extra.dq_tensor_uid = 27;
        extra.dk_tensor_uid = 28;
        extra.dv_tensor_uid = 29;
        extra.attn_scale_value = 0.35F;
        extra.right_bound = 0;
        extra.diagonal_alignment = DiagonalAlignment::BOTTOM_RIGHT;
        add(21, "Q2", spec.io, qStrides, qDims);
        add(22, "K2", spec.io, kStrides, kDims);
        add(23, "V2", spec.io, kStrides, kDims);
        add(24, "O2", spec.io, qStrides, qDims);
        add(25, "dO2", spec.io, qStrides, qDims);
        add(26, "Stats2", spec.statsType, statsStrides, spec.statsDims);
        add(27, "dQ2", spec.io, qStrides, qDims);
        add(28, "dK2", spec.io, kStrides, kDims);
        add(29, "dV2", spec.io, kStrides, kDims);
        const auto extraAttrs = CreateSdpaBackwardAttributes(builder, &extra);
        nodes.push_back(CreateNodeDirect(builder,
                                         "sdpa_bwd_node2",
                                         DataType::FLOAT,
                                         NodeAttributes::SdpaBackwardAttributes,
                                         extraAttrs.Union()));
    }
    const auto graph = CreateGraphDirect(
        builder, "SdpaBwdGraph", spec.io, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace hipdnn_integration_tests::testing_support
