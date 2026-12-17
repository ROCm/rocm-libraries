// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

/**
 * @file CapturedGraphNodes.hpp
 * @brief A check of the node types of a HIP graph captured from an execute().
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

/// Passes when the captured @p graph is not empty and holds no memcpy node and no memset node.
///
/// What an engine's execute() enqueues on the stream becomes the graph's nodes: the metadata
/// fill is a kernel launch and so are the attention kernels, so the graph holds kernel nodes
/// and no copy or clear. A memcpy node means the execute copies memory, and for the metadata
/// that copy has a host source the plan owns, which every replay reads again; a memset node
/// means it clears device memory on the stream. Either is work the fill kernel exists to avoid,
/// and the output comparison cannot see it as long as the values written happen to be right.
inline void expectCapturedGraphHasNoMemcpyOrMemsetNode(hipGraph_t graph)
{
    size_t count = 0;
    ASSERT_EQ(hipGraphGetNodes(graph, nullptr, &count), hipSuccess);
    ASSERT_GT(count, 0U) << "the captured graph holds no node";
    std::vector<hipGraphNode_t> nodes(count);
    ASSERT_EQ(hipGraphGetNodes(graph, nodes.data(), &count), hipSuccess);
    ASSERT_EQ(count, nodes.size());

    for(size_t index = 0; index < count; ++index)
    {
        hipGraphNodeType type = hipGraphNodeTypeCount;
        ASSERT_EQ(hipGraphNodeGetType(nodes[index], &type), hipSuccess);
        EXPECT_NE(type, hipGraphNodeTypeMemcpy)
            << "node " << index << " of " << count << " is a memcpy node";
        EXPECT_NE(type, hipGraphNodeTypeMemset)
            << "node " << index << " of " << count << " is a memset node";
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
