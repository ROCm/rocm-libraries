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
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/SerializedGraphContainer.hpp>

namespace hipdnn_test_sdk::utilities
{

/// The precision a reference executor computes in for a node whose compute type is a
/// floating-point type narrower than float. Both reference executors (CPU and GPU) take one; it is
/// applied once, when a graph enters the executor, by rewriting the node compute types of a copy of
/// the graph.
enum class ReferenceComputePolicy
{
    /// A node compute type that is a floating-point type narrower than FLOAT (HALF, BFLOAT16 and
    /// the fp8, fp6 and fp4 types) runs in FLOAT. FLOAT and DOUBLE are kept, and so are the integer
    /// types, BOOLEAN and UNSET, whose arithmetic is not a rounding question. The default: a
    /// reference is the oracle an engine is compared against, and low-precision accumulation makes
    /// it noisier than the engines.
    AT_LEAST_FLOAT,
    /// The node's compute type exactly as the graph states it.
    GRAPH,
};

/// True for the floating-point data types narrower than FLOAT: HALF, BFLOAT16 and the fp8, fp6 and
/// fp4 types.
constexpr bool isFloatingPointNarrowerThanFloat(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FP8_E4M3:
    case DataType::FP8_E5M2:
    case DataType::FP8_E4M3_FNUZ:
    case DataType::FP8_E5M2_FNUZ:
    case DataType::FP8_E8M0:
    case DataType::FP6_E2M3:
    case DataType::FP6_E3M2:
    case DataType::FP4_E2M1:
        return true;
    default:
        return false;
    }
}

/// The compute type a node with compute type `compute` runs in under `policy`.
constexpr hipdnn_flatbuffers_sdk::data_objects::DataType
    effectiveComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType compute,
                         ReferenceComputePolicy policy)
{
    if(policy == ReferenceComputePolicy::AT_LEAST_FLOAT
       && isFloatingPointNarrowerThanFloat(compute))
    {
        return hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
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
/// policy raises), so a caller keeps working on its own buffer and pays no copy. It also returns
/// nullopt for a buffer that holds no valid graph (null, empty, truncated or corrupt): the caller's
/// own validation of the buffer then reports it, exactly as it does under GRAPH. A graph-and-plan
/// container that fails verification throws std::invalid_argument, as it does there. The copy is a
/// bare graph buffer: a serialized graph-and-plan container is unwrapped to its graph. Only node
/// compute types are read by the reference plans, so graph-level compute types are left as they
/// are.
inline std::optional<std::vector<uint8_t>>
    applyReferenceComputePolicy(const void* graphBuffer, size_t size, ReferenceComputePolicy policy)
{
    if(policy == ReferenceComputePolicy::GRAPH)
    {
        return std::nullopt;
    }

    // The same verification GraphWrapper applies; the buffer is not read before it passes.
    const auto wrapper
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper::fromSerializedBlob(
            graphBuffer, size);
    if(!wrapper.isValid())
    {
        return std::nullopt;
    }
    const auto blob = wrapper.bytes();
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
