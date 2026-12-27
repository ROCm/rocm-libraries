// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "UnifiedAttentionMetadataFillSupport.hpp"

/**
 * @file IntegrationGpuGfx950AttentionUnifiedMetadataFill.cpp
 * @brief hipkernel:Gfx950AttentionUnified2D and hipkernel:Gfx950AttentionUnified3D end to end
 *        through the frontend on a gfx950 device: the block table, sequence lengths and query
 *        offsets each writes into the caller's workspace on every execute(), and a captured
 *        execute() that replays, while the plan is alive and after the plan and the handle
 *        that built it are destroyed, and a plan per device on a host with two or more gfx950 devices.
 *
 * The scenarios are UnifiedAttentionMetadataFillSupport.hpp's. Both graphs are 300 sequences,
 * GQA 8 / 2 at D128, so the identity block table has 300 * Skv / block_size entries: at least
 * 300 for every block size up to 64 (the 2D graph has 64 keys, the 3D one 512), more than the
 * 256 one workgroup of a fill launch covers. The 2D graph is a short prefill of 16 query
 * tokens, the 3D graph a decode of one, so the CPU reference stays cheap.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

constexpr ServedEngine ENGINE_2D{"hipkernel:Gfx950AttentionUnified2D", "gfx950"};
constexpr ServedEngine ENGINE_3D{"hipkernel:Gfx950AttentionUnified3D", "gfx950"};

IngestorSdpaGraphSpec prefillSpec()
{
    return IngestorSdpaGraphSpec{hipdnn_frontend::DataType::BFLOAT16,
                                 /*headSize=*/128,
                                 /*queryHeads=*/8,
                                 /*kvHeads=*/2,
                                 SdpaMask::BOUNDS_TOP_LEFT,
                                 /*batch=*/300,
                                 /*seqQ=*/16,
                                 /*seqKv=*/64};
}

IngestorSdpaGraphSpec decodeSpec()
{
    return IngestorSdpaGraphSpec{hipdnn_frontend::DataType::BFLOAT16,
                                 /*headSize=*/128,
                                 /*queryHeads=*/8,
                                 /*kvHeads=*/2,
                                 SdpaMask::BOUNDS_BOTTOM_RIGHT,
                                 /*batch=*/300,
                                 /*seqQ=*/1,
                                 /*seqKv=*/512};
}

class IntegrationGpuGfx950AttentionUnifiedMetadataFill : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx950AttentionUnifiedMetadataFill()
        : MetadataFillFixture("gfx950-unified-fill-")
    {
    }
};

class IntegrationGpuGfx950AttentionUnifiedMetadataFillCapture : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx950AttentionUnifiedMetadataFillCapture()
        : MetadataFillFixture("gfx950-unified-fill-capture-")
    {
    }
};

class IntegrationGpuGfx950AttentionUnifiedMetadataFillMultiDevice
    : public MultiDeviceMetadataFillFixture
{
protected:
    IntegrationGpuGfx950AttentionUnifiedMetadataFillMultiDevice()
        : MultiDeviceMetadataFillFixture("gfx950-unified-fill-multi-device-")
    {
    }
};

} // namespace

TEST_P(IntegrationGpuGfx950AttentionUnifiedMetadataFill,
       MatchesTheCpuReferenceWhenTheWorkspaceIsPoisonedBetweenExecutes)
{
    expectEveryExecuteWritesItsMetadata();
}

TEST_P(IntegrationGpuGfx950AttentionUnifiedMetadataFillCapture, ReplaysWhileThePlanIsAlive)
{
    expectCapturedReplaysWhileThePlanIsAlive();
}

TEST_P(IntegrationGpuGfx950AttentionUnifiedMetadataFillCapture,
       ReplaysAfterThePlanAndTheHandleAreDestroyed)
{
    expectCapturedReplaysSurviveThePlanAndTheHandle();
}

TEST_P(IntegrationGpuGfx950AttentionUnifiedMetadataFillMultiDevice, EachDeviceRunsItsOwnPlan)
{
    expectEachDeviceRunsItsOwnPlan();
}

TEST_P(IntegrationGpuGfx950AttentionUnifiedMetadataFillMultiDevice,
       TwoDevicesRunTheirOwnPlansInterleaved)
{
    expectTwoDevicesRunTheirOwnPlansInterleaved();
}

namespace
{

std::vector<FillCase> multiDeviceCases()
{
    return {{"Unified2DBatch300", ENGINE_2D, prefillSpec(), hipStreamCaptureModeGlobal},
            {"Unified3DBatch300", ENGINE_3D, decodeSpec(), hipStreamCaptureModeGlobal}};
}

std::vector<FillCase> reusedWorkspaceCases()
{
    return {{"Unified2DBatch300", ENGINE_2D, prefillSpec(), hipStreamCaptureModeGlobal},
            {"Unified3DBatch300", ENGINE_3D, decodeSpec(), hipStreamCaptureModeGlobal}};
}

std::vector<FillCase> captureCases()
{
    return {
        {"Unified2DBatch300Global", ENGINE_2D, prefillSpec(), hipStreamCaptureModeGlobal},
        {"Unified2DBatch300ThreadLocal", ENGINE_2D, prefillSpec(), hipStreamCaptureModeThreadLocal},
        {"Unified3DBatch300Global", ENGINE_3D, decodeSpec(), hipStreamCaptureModeGlobal},
        {"Unified3DBatch300ThreadLocal", ENGINE_3D, decodeSpec(), hipStreamCaptureModeThreadLocal}};
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx950AttentionUnifiedMetadataFill,
                         ::testing::ValuesIn(reusedWorkspaceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx950AttentionUnifiedMetadataFillMultiDevice,
                         ::testing::ValuesIn(multiDeviceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx950AttentionUnifiedMetadataFillCapture,
                         ::testing::ValuesIn(captureCases()),
                         fillCaseName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
