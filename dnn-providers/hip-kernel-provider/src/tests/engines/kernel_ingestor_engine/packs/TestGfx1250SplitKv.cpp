// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <gtest/gtest.h>
#include <optional>

#include "engines/gfx1250_sdpa_engine/AlgorithmPlans.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{
constexpr size_t WORKSPACE_SLACK = 31;
constexpr size_t FOUR_SPLIT_BYTES = 2129920 + WORKSPACE_SLACK;
constexpr size_t TWO_SPLIT_BYTES = 1064960 + WORKSPACE_SLACK;

SdpaGraphSpec qualifiedSpec()
{
    SdpaGraphSpec spec;
    spec.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    spec.layout = SdpaLayout::BSHD;
    spec.batch = 1;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.seqLenQ = 32;
    spec.seqLenKv = 8192;
    spec.headDim = 128;
    return spec;
}

std::optional<size_t> workspaceFor(const SdpaGraphSpec& spec, size_t cap)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties{};
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(spec), properties);
    return gfx1250_sdpa_engine::forwardWorkspace(graph.context(), cap);
}

TEST(TestGfx1250SplitKv, QualifiedQ32ScheduleHonorsExactWorkspaceBoundaries)
{
    const auto spec = qualifiedSpec();
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES + 1), FOUR_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), FOUR_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES - 1), TWO_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, TWO_SPLIT_BYTES), TWO_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, TWO_SPLIT_BYTES - 1), 0U);
}

TEST(TestGfx1250SplitKv, NearbyGraphsKeepTheirIncumbentSchedules)
{
    auto spec = qualifiedSpec();
    spec.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.layout = SdpaLayout::BHSD;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.seqLenKv = 8193;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), 0U);
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing
