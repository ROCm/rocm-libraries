// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/detail/RaggedSdpaDensify.hpp>

namespace hipdnn_test_sdk::utilities
{

/// Length tensor binding for a ragged SDPA tensor: the length tensor uid and whether it is
/// cumulative (cu_seq_len_q / cu_seq_len_kv, INT32 [B + 1, 1, 1, 1]) rather than per-sequence
/// (seq_len_q / seq_len_kv, INT32 [B, 1, 1, 1]).
struct RaggedLengthUid
{
    int64_t uid = 0;
    bool isCumulative = false;

    bool operator==(const RaggedLengthUid& other) const
    {
        return uid == other.uid && isCumulative == other.isCumulative;
    }

    bool operator!=(const RaggedLengthUid& other) const
    {
        return !(*this == other);
    }
};

/// Maps each ragged tensor uid of an SDPA graph to the uid (and cumulative flag) of its node's
/// length tensor. Lengths belong to the node (seq_len_* or cu_seq_len_*), while
/// ragged_offset_tensor_uid stays the tensor's per-batch origin.
///  - seq_len_q / cu_seq_len_q:   Q, O, Stats, Max, Sum_exp (forward); Q, O, dO, dQ, Stats (bwd).
///  - seq_len_kv / cu_seq_len_kv: K, V (forward); K, V, dK, dV (backward).
/// A tensor has no entry when it is not ragged or when its node has no length tensor for its role.
/// Throws std::invalid_argument when one side sets both seq_len_* and cu_seq_len_* or when one
/// ragged tensor is bound to two different length tensors.
inline std::unordered_map<int64_t, RaggedLengthUid>
    raggedLengthSpecs(const hipdnn_flatbuffers_sdk::data_objects::Graph& graph)
{
    std::unordered_map<int64_t, RaggedLengthUid> lengthUids;
    if(graph.tensors() == nullptr || graph.nodes() == nullptr)
    {
        return lengthUids;
    }

    std::unordered_set<int64_t> raggedUids;
    for(const auto* tensor : *graph.tensors())
    {
        if(tensor->ragged_offset_tensor_uid().has_value())
        {
            raggedUids.insert(tensor->uid());
        }
    }
    if(raggedUids.empty())
    {
        return lengthUids;
    }

    const auto resolveSide = [](const std::optional<int64_t>& seqLen,
                                const std::optional<int64_t>& cuSeqLen,
                                const char* sideName) -> std::optional<RaggedLengthUid> {
        if(seqLen.has_value() && cuSeqLen.has_value())
        {
            throw std::invalid_argument(std::string("raggedLengthSpecs: both seq_len_") + sideName
                                        + " and cu_seq_len_" + sideName + " are set");
        }
        if(seqLen.has_value())
        {
            return RaggedLengthUid{*seqLen, false};
        }
        if(cuSeqLen.has_value())
        {
            return RaggedLengthUid{*cuSeqLen, true};
        }
        return std::nullopt;
    };

    // The q-packed roles take qLength, the k-packed roles kvLength (sdpaRoles' queryPacking).
    const auto bind = [&](const std::vector<detail::ragged_densify_detail::Role>& roles,
                          const std::optional<RaggedLengthUid>& qLength,
                          const std::optional<RaggedLengthUid>& kvLength) {
        for(const bool queryPacking : {true, false})
        {
            const auto& length = queryPacking ? qLength : kvLength;
            if(!length.has_value())
            {
                continue;
            }
            for(const auto& role : roles)
            {
                if(role.queryPacking != queryPacking || raggedUids.count(role.uid) == 0)
                {
                    continue;
                }
                const auto [it, inserted] = lengthUids.emplace(role.uid, *length);
                if(!inserted && it->second != *length)
                {
                    throw std::invalid_argument(
                        "raggedLengthSpecs: ragged tensor " + std::to_string(role.uid)
                        + " is bound to two seq_len tensors, " + std::to_string(it->second.uid)
                        + " and " + std::to_string(length->uid));
                }
            }
        }
    };

    for(const auto* node : *graph.nodes())
    {
        if(const auto* fwd = node->attributes_as_SdpaAttributes(); fwd != nullptr)
        {
            const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::SdpaAttributesT> attrs(
                fwd->UnPack());
            const auto roles = detail::ragged_densify_detail::sdpaRoles(*attrs);
            const auto hasRaggedSide = [&](bool queryPacking) {
                for(const auto& role : roles)
                {
                    if(role.queryPacking == queryPacking && raggedUids.count(role.uid) != 0)
                    {
                        return true;
                    }
                }
                return false;
            };
            bind(roles,
                 hasRaggedSide(true)
                     ? resolveSide(attrs->seq_len_q_tensor_uid, attrs->cu_seq_len_q_tensor_uid, "q")
                     : std::nullopt,
                 hasRaggedSide(false) ? resolveSide(attrs->seq_len_kv_tensor_uid,
                                                    attrs->cu_seq_len_kv_tensor_uid,
                                                    "kv")
                                      : std::nullopt);
        }
        else if(const auto* bwd = node->attributes_as_SdpaBackwardAttributes(); bwd != nullptr)
        {
            const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributesT>
                attrs(bwd->UnPack());
            std::optional<RaggedLengthUid> qLen;
            if(attrs->seq_len_q_tensor_uid.has_value())
            {
                qLen = RaggedLengthUid{*attrs->seq_len_q_tensor_uid, false};
            }
            std::optional<RaggedLengthUid> kvLen;
            if(attrs->seq_len_kv_tensor_uid.has_value())
            {
                kvLen = RaggedLengthUid{*attrs->seq_len_kv_tensor_uid, false};
            }
            bind(detail::ragged_densify_detail::sdpaRoles(*attrs), qLen, kvLen);
        }
    }

    return lengthUids;
}

/// Backward-compatible projection of raggedLengthSpecs() returning each ragged tensor's length
/// tensor uid (seq_len_* or cu_seq_len_*). Prefer raggedLengthSpecs() when cumulative lengths
/// need to be distinguished from per-sequence lengths.
inline std::unordered_map<int64_t, int64_t>
    raggedLengthUids(const hipdnn_flatbuffers_sdk::data_objects::Graph& graph)
{
    const auto specs = raggedLengthSpecs(graph);
    std::unordered_map<int64_t, int64_t> uids;
    uids.reserve(specs.size());
    for(const auto& [tensorUid, spec] : specs)
    {
        uids.emplace(tensorUid, spec.uid);
    }
    return uids;
}

} // namespace hipdnn_test_sdk::utilities
