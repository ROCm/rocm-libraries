// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_frontend/Types.hpp>

#include "FlydslSdpaFrontendGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{
namespace
{
struct AotritonCase
{
    const char* name;
    FrontendSdpaSpec spec;
    bool stridedOutput = false;
    bool expectStaticCausal = false;
};
} // namespace

template <>
struct LaneNeedsFlydsl<AotritonCase> : std::false_type
{
};

namespace
{
class IntegrationGpuAotritonSdpaGfx1250 : public IntegrationGpuFlydslFrontendLane<AotritonCase>
{
protected:
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        // An uncleared persistent queue starts past the last tile and silently leaves
        // every output untouched. Use the same stream as the graph's execute.
        ASSERT_EQ(hipMemsetAsync(workspace, 0x55, bytes, _stream), hipSuccess);
    }
};

std::vector<AotritonCase> cases()
{
    using hipdnn_frontend::DataType;
    using hipdnn_frontend::DiagonalAlignment;

    FrontendSdpaSpec spec;
    spec.engine = "hipkernel:aotriton_sdpa_gfx1250";
    spec.engineArch = "gfx1250";
    spec.pinnedArchRun = PinnedArchRun::ENGINE_ARCH_ONLY;

    std::vector<AotritonCase> result;
    const auto add
        = [&](const char* name, bool stridedOutput = false, bool expectStaticCausal = false) {
              spec.name = name;
              result.push_back({name, spec, stridedOutput, expectStaticCausal});
          };

    // Difference 194 is larger than any tile and not divisible by 16, 32 or 64.
    // Bottom-right has both all-masked workgroups and partially masked workgroups;
    // top-left on exactly the same rectangles must not inherit those empty rows.
    spec.seqQ = 261;
    spec.seqKv = 67;
    spec.headSize = 80;
    spec.valueHeadSize = 48;
    spec.scale = -0.125F;
    add("Bf16GqaBottomRightEmptyRows", true);
    spec.alignment = DiagonalAlignment::TOP_LEFT;
    add("Bf16GqaTopLeftSameRectangle", true);

    // Exact-width four-wave static ABI with zero scale inside the visible range.
    spec.dataType = DataType::HALF;
    spec.seqQ = 35;
    spec.seqKv = 77;
    spec.headSize = 64;
    spec.valueHeadSize.reset();
    spec.scale = 0.0F;
    spec.kvHeads = spec.queryHeads;
    add("Fp16ExactTopLeftZeroScale", false, true);

    // Exact-width nonpersistent ABI, no LSE. Make this an MQA case.
    spec.rightBound.reset();
    spec.kvHeads = 1;
    spec.withStats = false;
    spec.scale = 0.125F;
    add("Fp16ExactUnmaskedNullStats");

    // Padded nonpersistent ABI; V is now wider than Q/K, so tiling from Q/K
    // alone would drop output columns. Both dimensions also have tail lanes.
    spec.dataType = DataType::FLOAT;
    spec.withStats = true;
    spec.seqQ = 19;
    spec.seqKv = 37;
    spec.headSize = 35;
    spec.valueHeadSize = 73;
    spec.scale = 0.17F;
    add("FloatUnequalWiderVUnmasked", true);

    // A top-left boundary tile cannot see any key at or after Sq, even
    // though those keys are still allocated and might be in the same tile.
    spec.dataType = DataType::HALF;
    spec.seqQ = 5;
    spec.seqKv = 64;
    spec.headSize = 64;
    spec.valueHeadSize.reset();
    spec.rightBound = 0;
    spec.unseenKeyValue = std::numeric_limits<float>::quiet_NaN();
    add("Fp16TopLeftIgnoresInvisibleNanKv", false, true);

    spec.dataType = DataType::BFLOAT16;
    spec.unseenKeyValue.reset();
    spec.seqQ = 1101;
    spec.seqKv = 1025;
    spec.headSize = 128;
    spec.queryHeads = 4;
    spec.kvHeads = 2;
    spec.alignment = DiagonalAlignment::BOTTOM_RIGHT;
    add("Bf16FourWaveBottomRightEmptyRowsAndTails", true, true);
    return result;
}

TEST_P(IntegrationGpuAotritonSdpaGfx1250, PinnedForwardMatchesCpu)
{
    const auto& c = GetParam();
    auto graph = buildFrontendSdpaGraph(c.spec);
    if(c.stridedOutput)
    {
        const auto& s = c.spec;
        const auto width = s.valueHeadSize.value_or(s.headSize);
        // Q/K/V are token-major. Give output head-major pitch and give stats
        // token-major pitch to catch reused or transposed output/LSE strides.
        graph.output->set_stride({s.queryHeads * s.seqQ * width, s.seqQ * width, width, 1});
        graph.stats->set_stride({s.seqQ * s.queryHeads, 1, s.queryHeads, 1});
    }
    validateServeAndVerify(graph, c.spec.dataType);
    if(c.expectStaticCausal && !HasFatalFailure() && !IsSkipped())
    {
        int64_t bytes = -1;
        const auto result = graph.graph->get_workspace_size(bytes);
        ASSERT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
        EXPECT_EQ(bytes, 0) << "selected a persistent fallback instead of the static candidate";
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationGpuAotritonSdpaGfx1250,
                         ::testing::ValuesIn(cases()),
                         [](const auto& info) { return std::string(info.param.name); });
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::integration
