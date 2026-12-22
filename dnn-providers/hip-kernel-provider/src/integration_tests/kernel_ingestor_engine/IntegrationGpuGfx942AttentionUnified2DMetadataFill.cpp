// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "UnifiedAttentionMetadataFillSupport.hpp"

/**
 * @file IntegrationGpuGfx942AttentionUnified2DMetadataFill.cpp
 * @brief hipkernel:Gfx942AttentionUnified2D end to end through the frontend on a gfx942
 *        device: the block table, sequence lengths and query offsets it writes into the
 *        caller's workspace on every execute(), and a captured execute() that replays, while
 *        the plan is alive and after the plan and the handle that built it are destroyed, and a plan
 *        per device on a host with two or more gfx942 devices.
 *
 * The scenarios are UnifiedAttentionMetadataFillSupport.hpp's. The graph is 300 sequences of
 * 16 query tokens against 64 keys, GQA 8 / 2 at D128: the identity block table has
 * 300 * 64 / block_size entries, which is at least 300 for every block size up to 64, more than
 * the 256 one workgroup of a fill launch covers. The key length is short and the query length
 * small so the CPU reference stays cheap.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

constexpr ServedEngine ENGINE{"hipkernel:Gfx942AttentionUnified2D", "gfx942"};

IngestorSdpaGraphSpec prefillSpec()
{
    return IngestorSdpaGraphSpec{hipdnn_frontend::DataType::BFLOAT16,
                                 /*headSize=*/128,
                                 /*queryHeads=*/8,
                                 /*kvHeads=*/2,
                                 SdpaMask::BOUNDS_BOTTOM_RIGHT,
                                 /*batch=*/300,
                                 /*seqQ=*/16,
                                 /*seqKv=*/64};
}

class IntegrationGpuGfx942AttentionUnified2DMetadataFill : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified2DMetadataFill()
        : MetadataFillFixture("gfx942-unified-2d-fill-")
    {
    }
};

class IntegrationGpuGfx942AttentionUnified2DMetadataFillCapture : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified2DMetadataFillCapture()
        : MetadataFillFixture("gfx942-unified-2d-fill-capture-")
    {
    }
};

class IntegrationGpuGfx942AttentionUnified2DMetadataFillMultiDevice
    : public MultiDeviceMetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified2DMetadataFillMultiDevice()
        : MultiDeviceMetadataFillFixture("gfx942-unified-2d-fill-multi-device-")
    {
    }
};

} // namespace

TEST_P(IntegrationGpuGfx942AttentionUnified2DMetadataFill,
       MatchesTheCpuReferenceWhenTheWorkspaceIsPoisonedBetweenExecutes)
{
    expectEveryExecuteWritesItsMetadata();
}

TEST_P(IntegrationGpuGfx942AttentionUnified2DMetadataFillCapture, ReplaysWhileThePlanIsAlive)
{
    expectCapturedReplaysWhileThePlanIsAlive();
}

TEST_P(IntegrationGpuGfx942AttentionUnified2DMetadataFillCapture,
       ReplaysAfterThePlanAndTheHandleAreDestroyed)
{
    expectCapturedReplaysSurviveThePlanAndTheHandle();
}

TEST_P(IntegrationGpuGfx942AttentionUnified2DMetadataFillMultiDevice, EachDeviceRunsItsOwnPlan)
{
    expectEachDeviceRunsItsOwnPlan();
}

TEST_P(IntegrationGpuGfx942AttentionUnified2DMetadataFillMultiDevice,
       TwoDevicesRunTheirOwnPlansInterleaved)
{
    expectTwoDevicesRunTheirOwnPlansInterleaved();
}

namespace
{

std::vector<FillCase> multiDeviceCases()
{
    return {{"Batch300", ENGINE, prefillSpec(), hipStreamCaptureModeGlobal}};
}

std::vector<FillCase> reusedWorkspaceCases()
{
    return {{"Batch300", ENGINE, prefillSpec(), hipStreamCaptureModeGlobal}};
}

std::vector<FillCase> captureCases()
{
    return {{"Batch300Global", ENGINE, prefillSpec(), hipStreamCaptureModeGlobal},
            {"Batch300ThreadLocal", ENGINE, prefillSpec(), hipStreamCaptureModeThreadLocal}};
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified2DMetadataFill,
                         ::testing::ValuesIn(reusedWorkspaceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified2DMetadataFillMultiDevice,
                         ::testing::ValuesIn(multiDeviceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified2DMetadataFillCapture,
                         ::testing::ValuesIn(captureCases()),
                         fillCaseName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
