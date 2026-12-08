// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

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

// A decline is quiet: isApplicable() is false, every given text appears in an info record, and
// no record is logged at error.
template <typename PlanBuilder, typename Handle>
void expectQuietDecline(const PlanBuilder& planBuilder,
                        const Handle& handle,
                        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                        const std::vector<std::string>& infoTexts = {})
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(planBuilder.isApplicable(handle, graph));
    for(const auto& text : infoTexts)
    {
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, text))
            << recorder.getRecordedLogsAsString();
    }
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_ERROR), 0U)
        << recorder.getRecordedLogsAsString();
}

} // namespace hipblaslt_plugin_test
