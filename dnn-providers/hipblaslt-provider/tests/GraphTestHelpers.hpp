// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <string>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

namespace hipblaslt_plugin_test
{

// Re-serializes the graph without the tensor of the given name, so a node that refers to
// it finds nothing in the tensor map.
inline flatbuffers::FlatBufferBuilder
    withoutTensorNamed(const flatbuffers::FlatBufferBuilder& source, const std::string& name)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&name](auto& graph) {
        graph.tensors.erase(
            std::remove_if(graph.tensors.begin(),
                           graph.tensors.end(),
                           [&name](const auto& tensor) { return tensor->name == name; }),
            graph.tensors.end());
    });
}

} // namespace hipblaslt_plugin_test
