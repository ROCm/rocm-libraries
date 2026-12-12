// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see TestFlydslRmsNormEngine.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdDeviceHarness.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSmallSq.hpp"

/**
 * @file TestFlydslSdpaBwdSplitSmallSqDevice.cpp
 * @brief The split engine on gfx11 head-dim-16 backward graphs of short query length: the
 *        object the engine selects, and the gradients it produces against the reference.
 *
 * A gfx11 dQ row at head-dim tile 16 with `block_m` 16, and a dK/dV row with `block_q` 16, rank
 * above the policy-tile rows of the same tile and serve a graph up to Sq 128
 * (SMALL_SQ_MAX_DQ, SMALL_SQ_MAX_DKDV in FlydslSdpaBwdSplitNative.cpp); above it the policy-tile
 * rows (dQ `block_m` 256, dK/dV `block_q` 32) are the only candidates. Every case runs the
 * graph unpinned, as an application does, asserts which object each of the dK/dV and dQ stages
 * launches, and compares the gradients with the reference. A graph of head dim 17 or more is
 * served by a larger tile and is only compared with the reference. The host counterpart, over
 * synthetic rows, is TestFlydslSdpaBwdSplitSmallSq.cpp. The suite skips off gfx11.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;

/// The query tile of the policy rows of the same head-dim tile (dQ: 16 waves of 16 rows).
constexpr int64_t POLICY_BLOCK_M = 256;
constexpr int64_t POLICY_BLOCK_Q = 32;

struct SmallSqParam
{
    DataType dtype;
    int64_t seqQ;
    int64_t headDim;
};

std::vector<SmallSqParam> smallSqParams()
{
    std::vector<SmallSqParam> params;
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        // The Sq grid at head dim 16, across the threshold.
        for(const int64_t seqQ : {1, 2, 4, 8, 16, 32, 64, 128, 129, 256})
        {
            params.push_back({dtype, seqQ, 16});
        }
        // Odd head dims, at a decode and a small prefill length: those up to 16 are padded into
        // the tile-16 rows, the others are served by a larger tile.
        for(const int64_t headDim : {1, 3, 7, 9, 15, 17, 31, 33, 63, 65, 100, 130, 250})
        {
            params.push_back({dtype, 1, headDim});
            params.push_back({dtype, 16, headDim});
        }
    }
    return params;
}

std::string paramName(const ::testing::TestParamInfo<SmallSqParam>& info)
{
    return std::string(info.param.dtype == DataType::HALF ? "F16" : "Bf16") + "_Sq"
           + std::to_string(info.param.seqQ) + "_D" + std::to_string(info.param.headDim);
}

class TestGpuFlydslSdpaBwdSplitSmallSqDevice : public FlydslSdpaBwdDevice,
                                               public ::testing::WithParamInterface<SmallSqParam>
{
protected:
    TestGpuFlydslSdpaBwdSplitSmallSqDevice()
        : FlydslSdpaBwdDevice(SPLIT_OPS)
    {
    }

    void SetUp() override
    {
        FlydslSdpaBwdDevice::SetUp();
        if(!IsSkipped() && packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
        {
            GTEST_SKIP() << "gfx11 only";
        }
    }
};

/// Asserts that the object @p kernel of @p slot has the query tile the graph's Sq calls for:
/// the small tile up to SMALL_SQ_MAX, the policy tile above it. @p blockField names the knob,
/// `block_m` for dQ and `block_q` for dK/dV.
void expectQueryTile(const hipdnn_plugin_sdk::ingestor::KernelDefinition* kernel,
                     const char* slot,
                     const char* blockField,
                     int64_t policyBlock,
                     int64_t seqQ)
{
    if(kernel == nullptr)
    {
        return;
    }
    EXPECT_EQ(intField(*kernel, "head_dim"), SMALL_TILE)
        << slot << " object " << kernel->name << " is not a head-dim-16 object";
    EXPECT_EQ(intField(*kernel, blockField), seqQ <= SMALL_SQ_MAX ? SMALL_BLOCK : policyBlock)
        << slot << " object " << kernel->name << " at Sq " << seqQ << ": " << blockField;
}

TEST_P(TestGpuFlydslSdpaBwdSplitSmallSqDevice, SelectsTheQueryTileOfItsSqAndMatchesTheReference)
{
    const auto& p = GetParam();
    BwdCase c;
    c.dtype = p.dtype;
    // A small batch and key length keep the double-precision host reference cheap; the shape is
    // MQA like the decode graph.
    c.batch = 8;
    c.heads = 4;
    c.kvHeads = 1;
    c.seqQ = p.seqQ;
    c.seqKv = 256;
    c.headDim = p.headDim;

    const auto builder = buildSdpaBwdGraph(specOf(c));
    const auto graph = wrap(builder);
    core::Container container;
    auto& manager = container.getEngineManager();
    Handle handle;
    const auto engineId = idOf(SPLIT_ENGINE);

    const auto applicable = manager.getApplicableEngineIds(handle, graph);
    ASSERT_NE(std::find(applicable.begin(), applicable.end(), engineId), applicable.end())
        << SPLIT_ENGINE << " does not claim the graph";

    hipdnn_test_sdk::utilities::MockEngineConfig config;
    stubEngineId(config, engineId);
    Context context;
    ASSERT_NO_THROW(manager.initializeExecutionContext(handle, graph, config, context));
    ASSERT_TRUE(context.hasValidPlan());

    if(p.headDim <= SMALL_TILE)
    {
        expectQueryTile(stageKernelOf(context, "dkdv"), "dkdv", "block_q", POLICY_BLOCK_Q, p.seqQ);
        expectQueryTile(stageKernelOf(context, "dq"), "dq", "block_m", POLICY_BLOCK_M, p.seqQ);
    }

    withCaseTypes(c, [&](auto types) {
        using Types = decltype(types);
        expectPlanMatchesReference<typename Types::Q, typename Types::Bias>(
            c, context.plan(), handle);
    });
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdSplitSmallSqDevice,
                         ::testing::ValuesIn(smallSqParams()),
                         paramName);

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
