// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"

/**
 * @file FlydslSdpaBwdTestGraphs.hpp
 * @brief Raw flatbuffer SdpaBackwardAttributes graphs for the shared backward matcher's suite.
 *
 * The default graph is the one the hipDNN test SDK's createValidSdpaBwdGraph builds: f16,
 * B=2, H=8, S=16, D=64, head-major dense strides, uids 1..9, no mask, no bias, no dropout.
 * A test states what it changes with SdpaBwdSpec::withEdit, which edits the graph's tensor
 * attributes, node attributes and graph-level flags before they are serialized, so a decline
 * case and its accepting control differ in exactly the lines the edit names.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// The uids the default graph and the add* helpers assign.
namespace sdpa_bwd_uid
{
inline constexpr int64_t Q = 1;
inline constexpr int64_t K = 2;
inline constexpr int64_t V = 3;
inline constexpr int64_t O = 4;
inline constexpr int64_t DO = 5;
inline constexpr int64_t STATS = 6;
inline constexpr int64_t DQ = 7;
inline constexpr int64_t DK = 8;
inline constexpr int64_t DV = 9;
inline constexpr int64_t SCALE = 10;
inline constexpr int64_t BIAS = 11;
inline constexpr int64_t DBIAS = 12;
inline constexpr int64_t SEQ_LEN_Q = 13;
inline constexpr int64_t SEQ_LEN_KV = 14;
inline constexpr int64_t SEED = 15;
inline constexpr int64_t OFFSET = 16;
inline constexpr int64_t DROPOUT_MASK = 17;
inline constexpr int64_t DROPOUT_SCALE = 18;
inline constexpr int64_t DROPOUT_SCALE_INV = 19;
/// The uids addRagged assigns the offset tensors of q, k, v, o, do, dq, dk, dv and stats.
inline constexpr int64_t RAGGED_OFFSET_Q = 20;
inline constexpr int64_t RAGGED_OFFSET_K = 21;
inline constexpr int64_t RAGGED_OFFSET_V = 22;
inline constexpr int64_t RAGGED_OFFSET_O = 23;
inline constexpr int64_t RAGGED_OFFSET_DO = 24;
inline constexpr int64_t RAGGED_OFFSET_DQ = 25;
inline constexpr int64_t RAGGED_OFFSET_DK = 26;
inline constexpr int64_t RAGGED_OFFSET_DV = 27;
inline constexpr int64_t RAGGED_OFFSET_STATS = 28;
/// The uids addSink, addDsink and the rng_dump edit assign.
inline constexpr int64_t SINK = 29;
inline constexpr int64_t DSINK = 30;
inline constexpr int64_t RNG_DUMP = 31;
} // namespace sdpa_bwd_uid

/// A pass-by-value tensor's baked value; monostate for a tensor that has none.
using SdpaBwdTensorValue = std::variant<std::monostate, float, double, int32_t, int64_t>;

struct SdpaBwdTensor
{
    int64_t uid = 0;
    std::string name;
    hipdnn_flatbuffers_sdk::data_objects::DataType dtype
        = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    bool isVirtual = false;
    bool runtimePassByValue = false;
    SdpaBwdTensorValue value;
    std::optional<int64_t> raggedOffsetUid;
    int64_t alignment = 16;
    int64_t raggedOffsetMultiplier = 1;
};

/// Every SdpaBackwardAttributes field.
struct SdpaBwdAttributes
{
    int64_t q = sdpa_bwd_uid::Q;
    int64_t k = sdpa_bwd_uid::K;
    int64_t v = sdpa_bwd_uid::V;
    int64_t o = sdpa_bwd_uid::O;
    int64_t dO = sdpa_bwd_uid::DO;
    int64_t stats = sdpa_bwd_uid::STATS;
    int64_t dQ = sdpa_bwd_uid::DQ;
    int64_t dK = sdpa_bwd_uid::DK;
    int64_t dV = sdpa_bwd_uid::DV;
    std::optional<int64_t> scaleUid;
    std::optional<int64_t> biasUid;
    std::optional<int64_t> seqLenQUid;
    std::optional<int64_t> seqLenKvUid;
    std::optional<int64_t> seedUid;
    std::optional<int64_t> offsetUid;
    std::optional<int64_t> dropoutMaskUid;
    std::optional<int64_t> dropoutScaleUid;
    std::optional<int64_t> dropoutScaleInvUid;
    std::optional<int64_t> dbiasUid;
    bool alibiMask = false;
    bool paddingMask = false;
    bool causalMask = false;
    bool causalMaskBottomRight = false;
    std::optional<float> dropoutProbability;
    std::optional<float> attnScaleValue;
    std::optional<int64_t> leftBound;
    std::optional<int64_t> rightBound;
    hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment diagonalAlignment
        = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT;
    std::optional<int64_t> sinkUid;
    std::optional<int64_t> dsinkUid;
    std::optional<int64_t> rngDumpUid;
    bool isDeterministicAlgorithm = false;
    std::optional<int64_t> maxTotalSeqLenQ;
    std::optional<int64_t> maxTotalSeqLenKv;
};

/// The node's operation: the one the matcher serves, or a forward SDPA node.
enum class SdpaBwdNodeKind
{
    BACKWARD,
    FORWARD
};

/// The graph as a test edits it, before serialization.
struct SdpaBwdGraph
{
    int64_t batch = 0;
    int64_t heads = 0;
    int64_t kvHeads = 0;
    int64_t seqQ = 0;
    int64_t seqKv = 0;
    int64_t headDimQk = 0;
    int64_t headDimV = 0;
    std::vector<SdpaBwdTensor> tensors;
    SdpaBwdAttributes attributes;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    SdpaBwdNodeKind nodeKind = SdpaBwdNodeKind::BACKWARD;
    uint32_t nodeCount = 1;
    bool overrideShape = false;
    /// The graph's `min_required_engine_api_version` as the backend stamps it; unset, as the
    /// hand-built graphs of the matcher tests are, the graph reads as the 1.0.0 baseline and
    /// passes any engine's schema gate.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::EngineApiVersion> minRequiredEngineApi;

    /// The tensor named "q", "k", "v", "o", "do", "stats", "dq", "dk", "dv", or one an add*
    /// helper named.
    SdpaBwdTensor& tensor(std::string_view name)
    {
        for(auto& candidate : tensors)
        {
            if(candidate.name == name)
            {
                return candidate;
            }
        }
        throw std::out_of_range("no tensor named " + std::string(name));
    }
};

/// A graph the matcher is asked about: dimensions, then the edits applied in order. The row
/// strides of the default graph are the head dim rounded up to a 16-byte vector of its dtype.
struct SdpaBwdSpec
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dtype
        = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    int64_t batch = 2;
    int64_t heads = 8;
    int64_t kvHeads = 8;
    int64_t seqQ = 16;
    int64_t seqKv = 16;
    int64_t headDimQk = 64;
    int64_t headDimV = 64;
    std::vector<std::function<void(SdpaBwdGraph&)>> edits;

    /// A copy with @p edit applied after the edits already present.
    SdpaBwdSpec withEdit(std::function<void(SdpaBwdGraph&)> edit) const
    {
        auto copy = *this;
        copy.edits.push_back(std::move(edit));
        return copy;
    }
};

/// Element strides of a dense row-major tensor of @p dims.
inline std::vector<int64_t> denseStrides(const std::vector<int64_t>& dims)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for(size_t axis = dims.size() - 1; axis > 0; --axis)
    {
        strides[axis - 1] = strides[axis] * dims[axis];
    }
    return strides;
}

/// Head-major (B, H, S, D) strides whose rows are @p rowStride elements apart.
inline std::vector<int64_t> headMajorStrides(int64_t heads, int64_t seq, int64_t rowStride)
{
    return {heads * seq * rowStride, seq * rowStride, rowStride, 1};
}

inline int64_t ceilToEight(int64_t value)
{
    return (value + 7) / 8 * 8;
}

/// Elements of one 16-byte vector of @p dtype: 8 for f16 and bf16, 4 for FLOAT.
inline int64_t vectorElementsOf(hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    return dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT ? 4 : 8;
}

/// @p value rounded up to a whole vector of @p dtype.
inline int64_t ceilToVectorOf(hipdnn_flatbuffers_sdk::data_objects::DataType dtype, int64_t value)
{
    const auto vector = vectorElementsOf(dtype);
    return (value + vector - 1) / vector * vector;
}

/// A spec for an fp32 graph: FLOAT on every data tensor, bias and dBias.
inline SdpaBwdSpec fp32Spec()
{
    SdpaBwdSpec spec;
    spec.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    return spec;
}

/// The default graph for @p spec, with the spec's edits not yet applied.
inline SdpaBwdGraph makeSdpaBwdGraph(const SdpaBwdSpec& spec)
{
    namespace uid = sdpa_bwd_uid;
    SdpaBwdGraph graph;
    graph.batch = spec.batch;
    graph.heads = spec.heads;
    graph.kvHeads = spec.kvHeads;
    graph.seqQ = spec.seqQ;
    graph.seqKv = spec.seqKv;
    graph.headDimQk = spec.headDimQk;
    graph.headDimV = spec.headDimV;

    const auto add = [&](int64_t id,
                         const char* name,
                         hipdnn_flatbuffers_sdk::data_objects::DataType dtype,
                         std::vector<int64_t> dims,
                         std::vector<int64_t> strides) {
        SdpaBwdTensor tensor;
        tensor.uid = id;
        tensor.name = name;
        tensor.dtype = dtype;
        tensor.dims = std::move(dims);
        tensor.strides = std::move(strides);
        graph.tensors.push_back(std::move(tensor));
    };
    const std::vector<int64_t> qDims{spec.batch, spec.heads, spec.seqQ, spec.headDimQk};
    const std::vector<int64_t> kDims{spec.batch, spec.kvHeads, spec.seqKv, spec.headDimQk};
    const std::vector<int64_t> vDims{spec.batch, spec.kvHeads, spec.seqKv, spec.headDimV};
    const std::vector<int64_t> oDims{spec.batch, spec.heads, spec.seqQ, spec.headDimV};
    const auto rowQk = ceilToVectorOf(spec.dtype, spec.headDimQk);
    const auto rowV = ceilToVectorOf(spec.dtype, spec.headDimV);
    const auto qStrides = headMajorStrides(spec.heads, spec.seqQ, rowQk);
    const auto kStrides = headMajorStrides(spec.kvHeads, spec.seqKv, rowQk);
    const auto vStrides = headMajorStrides(spec.kvHeads, spec.seqKv, rowV);
    const auto oStrides = headMajorStrides(spec.heads, spec.seqQ, rowV);
    const std::vector<int64_t> statsDims{spec.batch, spec.heads, spec.seqQ, 1};
    const std::vector<int64_t> statsStrides{spec.heads * spec.seqQ, spec.seqQ, 1, 1};

    add(uid::Q, "q", spec.dtype, qDims, qStrides);
    add(uid::K, "k", spec.dtype, kDims, kStrides);
    add(uid::V, "v", spec.dtype, vDims, vStrides);
    add(uid::O, "o", spec.dtype, oDims, oStrides);
    add(uid::DO, "do", spec.dtype, oDims, oStrides);
    add(uid::STATS,
        "stats",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        statsDims,
        statsStrides);
    add(uid::DQ, "dq", spec.dtype, qDims, qStrides);
    add(uid::DK, "dk", spec.dtype, kDims, kStrides);
    add(uid::DV, "dv", spec.dtype, vDims, vStrides);
    return graph;
}

/// Adds a bias of @p dims (default dense [B, Hq, Sq, Skv]) in Q's dtype and names it.
inline SdpaBwdTensor& addBias(SdpaBwdGraph& graph, std::vector<int64_t> dims = {})
{
    if(dims.empty())
    {
        dims = {graph.batch, graph.heads, graph.seqQ, graph.seqKv};
    }
    SdpaBwdTensor tensor;
    tensor.uid = sdpa_bwd_uid::BIAS;
    tensor.name = "bias";
    tensor.dtype = graph.tensor("q").dtype;
    tensor.strides = denseStrides(dims);
    tensor.dims = std::move(dims);
    graph.attributes.biasUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
    return graph.tensors.back();
}

/// Adds a dBias with the bias's dims, strides and dtype, and names it.
inline SdpaBwdTensor& addDbias(SdpaBwdGraph& graph)
{
    SdpaBwdTensor tensor = graph.tensor("bias");
    tensor.uid = sdpa_bwd_uid::DBIAS;
    tensor.name = "dbias";
    graph.attributes.dbiasUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
    return graph.tensors.back();
}

/// Adds the sink tensor of dtype @p dtype, dense [1, Hq, 1, 1], and names it.
inline SdpaBwdTensor& addSink(SdpaBwdGraph& graph,
                              hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    SdpaBwdTensor tensor;
    tensor.uid = sdpa_bwd_uid::SINK;
    tensor.name = "sink";
    tensor.dtype = dtype;
    tensor.dims = {1, graph.heads, 1, 1};
    tensor.strides = denseStrides(tensor.dims);
    graph.attributes.sinkUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
    return graph.tensors.back();
}

/// Adds the dSink tensor of dtype @p dtype, dense [1, Hq, 1, 1], and names it.
inline SdpaBwdTensor& addDsink(SdpaBwdGraph& graph,
                               hipdnn_flatbuffers_sdk::data_objects::DataType dtype)
{
    SdpaBwdTensor tensor;
    tensor.uid = sdpa_bwd_uid::DSINK;
    tensor.name = "dsink";
    tensor.dtype = dtype;
    tensor.dims = {1, graph.heads, 1, 1};
    tensor.strides = denseStrides(tensor.dims);
    graph.attributes.dsinkUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
    return graph.tensors.back();
}

/// Adds the padded-varlen length tensors (INT32 [B, 1, 1, 1], device) and sets padding_mask.
inline void addSeqLens(SdpaBwdGraph& graph)
{
    const auto add = [&](int64_t id, const char* name) {
        SdpaBwdTensor tensor;
        tensor.uid = id;
        tensor.name = name;
        tensor.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::INT32;
        tensor.dims = {graph.batch, 1, 1, 1};
        tensor.strides = {1, 1, 1, 1};
        graph.tensors.push_back(std::move(tensor));
    };
    add(sdpa_bwd_uid::SEQ_LEN_Q, "seq_len_q");
    add(sdpa_bwd_uid::SEQ_LEN_KV, "seq_len_kv");
    graph.attributes.seqLenQUid = sdpa_bwd_uid::SEQ_LEN_Q;
    graph.attributes.seqLenKvUid = sdpa_bwd_uid::SEQ_LEN_KV;
    graph.attributes.paddingMask = true;
}

/// Makes the tensor named @p name ragged: an INT32 [B + 1, 1, 1, 1] device offset tensor with
/// the uid of its role (sdpa_bwd_uid::RAGGED_OFFSET_*) and a multiplier of @p multiplier.
inline void addRagged(SdpaBwdGraph& graph, std::string_view name, int64_t multiplier = 1)
{
    namespace uid = sdpa_bwd_uid;
    const std::array<std::pair<std::string_view, int64_t>, 9> roles{
        {{"q", uid::RAGGED_OFFSET_Q},
         {"k", uid::RAGGED_OFFSET_K},
         {"v", uid::RAGGED_OFFSET_V},
         {"o", uid::RAGGED_OFFSET_O},
         {"do", uid::RAGGED_OFFSET_DO},
         {"dq", uid::RAGGED_OFFSET_DQ},
         {"dk", uid::RAGGED_OFFSET_DK},
         {"dv", uid::RAGGED_OFFSET_DV},
         {"stats", uid::RAGGED_OFFSET_STATS}}};
    for(const auto& [role, id] : roles)
    {
        if(role != name)
        {
            continue;
        }
        SdpaBwdTensor offsets;
        offsets.uid = id;
        offsets.name = std::string(name) + "_offset";
        offsets.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::INT32;
        offsets.dims = {graph.batch + 1, 1, 1, 1};
        offsets.strides = {1, 1, 1, 1};
        graph.tensors.push_back(std::move(offsets));
        auto& owner = graph.tensor(name);
        owner.raggedOffsetUid = id;
        owner.raggedOffsetMultiplier = multiplier;
        return;
    }
    throw std::out_of_range("addRagged: no ragged role named " + std::string(name));
}

/// @p spec padded, with the tensors named in @p names ragged (multiplier @p multiplier), each
/// with an offset tensor of its own; a ragged Q brings ragged stats packed (H, T).
inline SdpaBwdSpec raggedOf(const SdpaBwdSpec& spec,
                            const std::vector<std::string>& names
                            = {"q", "k", "v", "o", "do", "dq", "dk", "dv"},
                            int64_t multiplier = 1)
{
    return spec.withEdit([names, multiplier](SdpaBwdGraph& g) {
        addSeqLens(g);
        for(const auto& name : names)
        {
            addRagged(g, name, multiplier);
            if(name == "q")
            {
                addRagged(g, "stats");
                g.tensor("stats").strides = {int64_t{1} << 20, g.batch * g.seqQ, 1, 1};
            }
        }
    });
}

/// Sets dropout probability @p probability with INT32 or INT64 seed and offset tensors
/// (1, 1, 1, 1), device or, with @p passByValue, carrying a baked value.
inline void addDropout(SdpaBwdGraph& graph,
                       float probability = 0.2F,
                       hipdnn_flatbuffers_sdk::data_objects::DataType seedType
                       = hipdnn_flatbuffers_sdk::data_objects::DataType::INT64,
                       bool passByValue = false)
{
    const auto add = [&](int64_t id, const char* name) {
        SdpaBwdTensor tensor;
        tensor.uid = id;
        tensor.name = name;
        tensor.dtype = seedType;
        tensor.dims = {1, 1, 1, 1};
        tensor.strides = {1, 1, 1, 1};
        if(passByValue)
        {
            if(seedType == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32)
            {
                tensor.value = int32_t{7};
            }
            else
            {
                tensor.value = int64_t{7};
            }
        }
        graph.tensors.push_back(std::move(tensor));
    };
    add(sdpa_bwd_uid::SEED, "seed");
    add(sdpa_bwd_uid::OFFSET, "offset");
    graph.attributes.seedUid = sdpa_bwd_uid::SEED;
    graph.attributes.offsetUid = sdpa_bwd_uid::OFFSET;
    graph.attributes.dropoutProbability = probability;
}

/// Adds an f32 scalar scale tensor, pass-by-value: carrying @p baked, or, without one,
/// supplied at execute.
inline SdpaBwdTensor& addScaleTensor(SdpaBwdGraph& graph, std::optional<float> baked)
{
    SdpaBwdTensor tensor;
    tensor.uid = sdpa_bwd_uid::SCALE;
    tensor.name = "scale";
    tensor.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    tensor.dims = {1};
    tensor.strides = {1};
    if(baked.has_value())
    {
        tensor.value = *baked;
    }
    else
    {
        tensor.runtimePassByValue = true;
    }
    graph.attributes.scaleUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
    return graph.tensors.back();
}

/// Adds a bias, and with @p withDbias a dBias of the same layout, whose batch axis is
/// broadcast (extent 1) when @p overBatch and whose head axis is when @p overHead. Its dtype is
/// @p biasType, Q's when unset, and its rows are @p rowPitch elements apart, a whole 16-byte
/// vector of the bias dtype when 0, as the matcher requires of a dBias.
inline void addBroadcastBias(SdpaBwdGraph& graph,
                             bool overBatch,
                             bool overHead,
                             bool withDbias,
                             std::optional<hipdnn_flatbuffers_sdk::data_objects::DataType> biasType
                             = std::nullopt,
                             int64_t rowPitch = 0)
{
    const int64_t batch = overBatch ? 1 : graph.batch;
    const int64_t heads = overHead ? 1 : graph.heads;
    auto& bias = addBias(graph, {batch, heads, graph.seqQ, graph.seqKv});
    if(biasType.has_value())
    {
        bias.dtype = *biasType;
    }
    const auto pitch = rowPitch != 0 ? rowPitch : ceilToVectorOf(bias.dtype, graph.seqKv);
    bias.strides = headMajorStrides(heads, graph.seqQ, pitch);
    if(withDbias)
    {
        addDbias(graph);
    }
}

/// @p spec with a bias broadcast over the batch and/or head axis; see addBroadcastBias.
inline SdpaBwdSpec
    withBroadcastBias(const SdpaBwdSpec& spec, bool overBatch, bool overHead, bool withDbias)
{
    return spec.withEdit(
        [=](SdpaBwdGraph& graph) { addBroadcastBias(graph, overBatch, overHead, withDbias); });
}

/// A graph whose head dims @p headDimQk and @p headDimV are not whole vectors of @p dtype,
/// with every row stride the next whole vector (the default graph's, ceil8 for 16-bit and
/// ceil4 for FLOAT).
inline SdpaBwdSpec oddHeadDimSpec(hipdnn_flatbuffers_sdk::data_objects::DataType dtype,
                                  int64_t headDimQk,
                                  int64_t headDimV)
{
    const auto vector = vectorElementsOf(dtype);
    if(headDimQk % vector == 0 || headDimV % vector == 0)
    {
        throw std::invalid_argument("oddHeadDimSpec: a head dim is a whole number of vectors");
    }
    SdpaBwdSpec spec;
    spec.dtype = dtype;
    spec.headDimQk = headDimQk;
    spec.headDimV = headDimV;
    return spec;
}

/// A dropout graph (probability 0.2, INT64 seed and offset on the device) whose query and key
/// lengths differ and whose key length is not a multiple of 4, so a Philox plane is not a
/// whole number of 4-wide draws per row.
inline SdpaBwdSpec dropoutSpecOfLengths(int64_t seqQ, int64_t seqKv)
{
    if(seqQ == seqKv || seqKv % 4 == 0)
    {
        throw std::invalid_argument(
            "dropoutSpecOfLengths: the lengths must differ and the key length not be a multiple "
            "of 4");
    }
    SdpaBwdSpec spec;
    spec.seqQ = seqQ;
    spec.seqKv = seqKv;
    return spec.withEdit([](SdpaBwdGraph& graph) { addDropout(graph); });
}

namespace detail
{

inline flatbuffers::Optional<int64_t> toFlatOptional(const std::optional<int64_t>& value)
{
    return value;
}

inline flatbuffers::Optional<float> toFlatOptional(const std::optional<float>& value)
{
    return value;
}

} // namespace detail

/// Serializes @p spec's graph with its edits applied.
inline flatbuffers::FlatBufferBuilder buildSdpaBwdGraph(const SdpaBwdSpec& spec)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    auto graph = makeSdpaBwdGraph(spec);
    for(const auto& edit : spec.edits)
    {
        edit(graph);
    }

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(const auto& tensor : graph.tensors)
    {
        auto valueType = data_objects::TensorValue::NONE;
        flatbuffers::Offset<void> value = 0;
        if(const auto* baked = std::get_if<float>(&tensor.value))
        {
            valueType = data_objects::TensorValue::Float32Value;
            value = builder.CreateStruct(data_objects::Float32Value(*baked)).Union();
        }
        else if(const auto* bakedDouble = std::get_if<double>(&tensor.value))
        {
            valueType = data_objects::TensorValue::Float64Value;
            value = builder.CreateStruct(data_objects::Float64Value(*bakedDouble)).Union();
        }
        else if(const auto* bakedInt = std::get_if<int32_t>(&tensor.value))
        {
            valueType = data_objects::TensorValue::Int32Value;
            value = builder.CreateStruct(data_objects::Int32Value(*bakedInt)).Union();
        }
        else if(const auto* bakedLong = std::get_if<int64_t>(&tensor.value))
        {
            valueType = data_objects::TensorValue::Int64Value;
            value = builder.CreateStruct(data_objects::Int64Value(*bakedLong)).Union();
        }
        tensors.push_back(data_objects::CreateTensorAttributesDirect(
            builder,
            tensor.uid,
            tensor.name.c_str(),
            tensor.dtype,
            &tensor.strides,
            &tensor.dims,
            tensor.isVirtual,
            valueType,
            value,
            tensor.runtimePassByValue,
            detail::toFlatOptional(tensor.raggedOffsetUid),
            tensor.alignment,
            tensor.raggedOffsetMultiplier));
    }

    const auto& a = graph.attributes;
    flatbuffers::Offset<void> attributes;
    data_objects::NodeAttributes attributesType;
    if(graph.nodeKind == SdpaBwdNodeKind::BACKWARD)
    {
        attributesType = data_objects::NodeAttributes::SdpaBackwardAttributes;
        attributes = data_objects::CreateSdpaBackwardAttributes(
                         builder,
                         a.q,
                         a.k,
                         a.v,
                         a.o,
                         a.dO,
                         a.stats,
                         a.dQ,
                         a.dK,
                         a.dV,
                         detail::toFlatOptional(a.scaleUid),
                         detail::toFlatOptional(a.biasUid),
                         detail::toFlatOptional(a.seqLenQUid),
                         detail::toFlatOptional(a.seqLenKvUid),
                         detail::toFlatOptional(a.seedUid),
                         detail::toFlatOptional(a.offsetUid),
                         detail::toFlatOptional(a.dropoutMaskUid),
                         detail::toFlatOptional(a.dropoutScaleUid),
                         detail::toFlatOptional(a.dropoutScaleInvUid),
                         detail::toFlatOptional(a.dbiasUid),
                         a.alibiMask,
                         a.paddingMask,
                         a.causalMask,
                         a.causalMaskBottomRight,
                         detail::toFlatOptional(a.dropoutProbability),
                         detail::toFlatOptional(a.attnScaleValue),
                         detail::toFlatOptional(a.leftBound),
                         detail::toFlatOptional(a.rightBound),
                         a.diagonalAlignment,
                         detail::toFlatOptional(a.sinkUid),
                         detail::toFlatOptional(a.dsinkUid),
                         detail::toFlatOptional(a.rngDumpUid),
                         a.isDeterministicAlgorithm,
                         detail::toFlatOptional(a.maxTotalSeqLenQ),
                         detail::toFlatOptional(a.maxTotalSeqLenKv))
                         .Union();
    }
    else
    {
        attributesType = data_objects::NodeAttributes::SdpaAttributes;
        data_objects::SdpaAttributesBuilder forward(builder);
        forward.add_q_tensor_uid(a.q);
        forward.add_k_tensor_uid(a.k);
        forward.add_v_tensor_uid(a.v);
        forward.add_o_tensor_uid(a.o);
        attributes = forward.Finish().Union();
    }

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.reserve(graph.nodeCount);
    for(uint32_t index = 0; index < graph.nodeCount; ++index)
    {
        nodes.push_back(data_objects::CreateNodeDirect(
            builder, "sdpa_bwd", graph.computeType, attributesType, attributes));
    }

    const auto graphOffset = data_objects::CreateGraphDirect(
        builder,
        "sdpa_bwd_test",
        data_objects::DataType::FLOAT,
        data_objects::DataType::FLOAT,
        spec.dtype,
        &tensors,
        &nodes,
        flatbuffers::nullopt,
        graph.overrideShape,
        graph.minRequiredEngineApi ? &*graph.minRequiredEngineApi : nullptr);
    builder.Finish(graphOffset);
    return builder;
}

/// What the shared backward matcher says about @p spec's graph under @p options.
inline std::variant<flydsl_sdpa_bwd::SdpaBwdProblem, flydsl_sdpa_bwd::Decline>
    matchSdpaBwdSpec(const SdpaBwdSpec& spec, const flydsl_sdpa_bwd::MatchOptions& options = {})
{
    const auto builder = buildSdpaBwdGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = "gfx950";
    properties.warpSize = 64;
    return flydsl_sdpa_bwd::matchSdpaBackward(
        hipdnn_plugin_sdk::ingestor::MatchContext{graph, 0, properties}, options);
}

/// What the matcher says about an already-built graph buffer under @p options, for graphs that
/// do not come from a spec (the hipDNN test SDK's createValidSdpaBwdGraph).
inline std::variant<flydsl_sdpa_bwd::SdpaBwdProblem, flydsl_sdpa_bwd::Decline>
    matchSdpaBwdBuffer(const flatbuffers::FlatBufferBuilder& builder,
                       const flydsl_sdpa_bwd::MatchOptions& options = {})
{
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = "gfx950";
    properties.warpSize = 64;
    return flydsl_sdpa_bwd::matchSdpaBackward(
        hipdnn_plugin_sdk::ingestor::MatchContext{graph, 0, properties}, options);
}

/// The default spec: the graph the header's description states, with no edit.
inline SdpaBwdSpec baseSpec()
{
    return SdpaBwdSpec{};
}

inline SdpaBwdSpec withCausal(const SdpaBwdSpec& spec)
{
    return spec.withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; });
}

/// A bias of the graph's full dims and, with @p withDbias, its gradient.
inline SdpaBwdSpec
    withBias(const SdpaBwdSpec& spec, bool withDbias, const std::vector<int64_t>& dims = {})
{
    return spec.withEdit([=](SdpaBwdGraph& g) {
        addBias(g, dims);
        if(withDbias)
        {
            addDbias(g);
        }
    });
}

/// A fake device address per tensor uid, and a workspace base; only ever compared.
inline uint64_t ptrOf(int64_t uid)
{
    return static_cast<uint64_t>(uid) * 0x100000;
}

inline constexpr uint64_t WORKSPACE = 0x70000000;

inline void* asPointer(uint64_t address)
{
    // A fake address, only ever compared and offset into, never dereferenced.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<void*>(static_cast<uintptr_t>(address));
}

/// Runs @p action and expects it to throw a BAD_PARAM plugin exception.
inline void expectBadParam(const std::function<void()>& action)
{
    try
    {
        action();
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << e.what();
        return;
    }
    FAIL() << "expected a BAD_PARAM exception";
}

/// A metadata field of type @p T, or nullptr when absent or of another type.
template <typename T>
const T* tryGetMetadataField(const hipdnn_plugin_sdk::ingestor::MetadataValues& values,
                             const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<T>(&it->second);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
