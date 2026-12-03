// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/SerializedGraphContainer.hpp>

namespace hipdnn_test_sdk::utilities
{

/// The precision a reference executor computes in for a node whose compute type is narrower than
/// float. Both reference executors (CPU and GPU) take one; it is applied once, when a graph enters
/// the executor, by rewriting the node compute types of a copy of the graph.
enum class ReferenceComputePolicy
{
    /// A node compute type of HALF or BFLOAT16 runs in FLOAT. FLOAT, DOUBLE and every other type
    /// are kept as the node states them. The default: a reference is the oracle an engine is
    /// compared against, and half-precision accumulation makes it noisier than the engines.
    AT_LEAST_FLOAT,
    /// The node's compute type exactly as the graph states it.
    GRAPH,
};

/// The compute type a node with compute type `compute` runs in under `policy`.
constexpr hipdnn_flatbuffers_sdk::data_objects::DataType
    effectiveComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType compute,
                         ReferenceComputePolicy policy)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(policy == ReferenceComputePolicy::AT_LEAST_FLOAT
       && (compute == DataType::HALF || compute == DataType::BFLOAT16))
    {
        return DataType::FLOAT;
    }
    return compute;
}

/// "float" for AT_LEAST_FLOAT, "graph" for GRAPH: the spellings parseReferenceComputePolicy accepts.
constexpr std::string_view toString(ReferenceComputePolicy policy)
{
    switch(policy)
    {
    case ReferenceComputePolicy::AT_LEAST_FLOAT:
        return "float";
    case ReferenceComputePolicy::GRAPH:
        return "graph";
    default:
        return "unknown";
    }
}

/// Parses "float" or "graph" (case-insensitive). Returns nullopt for anything else.
inline std::optional<ReferenceComputePolicy> parseReferenceComputePolicy(std::string_view text)
{
    std::string lowered(text);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if(lowered == toString(ReferenceComputePolicy::AT_LEAST_FLOAT))
    {
        return ReferenceComputePolicy::AT_LEAST_FLOAT;
    }
    if(lowered == toString(ReferenceComputePolicy::GRAPH))
    {
        return ReferenceComputePolicy::GRAPH;
    }
    return std::nullopt;
}

/// The graph repacked with every node compute type set to its effective one under `policy`: the
/// slow path of applyReferenceComputePolicy, for a buffer whose compute type field cannot be
/// changed in place. `graphBlob` is a bare graph buffer.
inline std::vector<uint8_t> repackGraphWithComputePolicy(const std::vector<uint8_t>& graphBlob,
                                                         ReferenceComputePolicy policy)
{
    const auto graph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(graphBlob.data());
    for(const auto& node : graph->nodes)
    {
        node->compute_data_type = effectiveComputeType(node->compute_data_type, policy);
    }
    flatbuffers::FlatBufferBuilder builder;
    hipdnn_flatbuffers_sdk::data_objects::FinishGraphBuffer(
        builder, hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

/// Applies `policy` to a serialized graph: a copy of the graph in which every node's compute type
/// is its effective one. The input buffer is not touched. Nodes are rewritten in place in the copy;
/// a buffer whose compute type field is absent is unpacked, changed and packed again.
///
/// Returns nullopt when the policy changes nothing (GRAPH, or no node with a compute type the
/// policy raises), so a caller keeps working on its own buffer and pays no copy. The copy is a bare
/// graph buffer: a serialized graph-and-plan container is unwrapped to its graph. Only node compute
/// types are read by the reference plans, so graph-level compute types are left as they are.
inline std::optional<std::vector<uint8_t>>
    applyReferenceComputePolicy(const void* graphBuffer, size_t size, ReferenceComputePolicy policy)
{
    if(policy == ReferenceComputePolicy::GRAPH)
    {
        return std::nullopt;
    }

    const auto blob
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::extractGraphBlob(graphBuffer, size);
    const auto* nodes = hipdnn_flatbuffers_sdk::data_objects::GetGraph(blob.data)->nodes();
    if(nodes == nullptr || std::none_of(nodes->begin(), nodes->end(), [policy](const auto* node) {
           return effectiveComputeType(node->compute_data_type(), policy)
                  != node->compute_data_type();
       }))
    {
        return std::nullopt;
    }

    std::vector<uint8_t> copy(blob.data, blob.data + blob.size);
    auto* mutableNodes
        = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(copy.data())->mutable_nodes();
    bool rewrittenInPlace = true;
    for(flatbuffers::uoffset_t i = 0; i < mutableNodes->size(); ++i)
    {
        auto* node = mutableNodes->GetMutableObject(i);
        const auto effective = effectiveComputeType(node->compute_data_type(), policy);
        if(effective != node->compute_data_type() && !node->mutate_compute_data_type(effective))
        {
            rewrittenInPlace = false;
        }
    }
    if(!rewrittenInPlace)
    {
        return repackGraphWithComputePolicy(copy, policy);
    }
    return copy;
}

} // namespace hipdnn_test_sdk::utilities
