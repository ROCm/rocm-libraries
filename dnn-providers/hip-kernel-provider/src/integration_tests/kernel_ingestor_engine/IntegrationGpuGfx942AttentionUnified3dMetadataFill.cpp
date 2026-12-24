// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "UnifiedAttentionMetadataFillSupport.hpp"

/**
 * @file IntegrationGpuGfx942AttentionUnified3dMetadataFill.cpp
 * @brief hipkernel:Gfx942AttentionUnified3d with its seqused_k and cu_seqlens_q written by the
 *        on-stream metadata fill kernel instead of a host copy, end to end through the
 *        frontend on a gfx942 device.
 *
 * The scenarios are UnifiedAttentionMetadataFillSupport.hpp's: the fill runs on every execute
 * (one workspace reused for two executes and filled with 0xFF before each), a captured execute
 * replays while the plan is alive and after the plan, the graph objects and the handle that
 * built it are destroyed (under a global and a thread-local capture), and a host with two or
 * more gfx942 devices runs a plan on each. Batch 1 and batch 257 are run: at 257 the
 * seqused_k and cu_seqlens_q arrays are longer than one 256-thread workgroup of the fill.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

constexpr ServedEngine ENGINE{"hipkernel:Gfx942AttentionUnified3d", "gfx942"};

/// One single-token decode graph, GQA 32 / 8 at D128, a short key length so the CPU reference
/// stays cheap at batch 257. Q/O are BSHD, K/V BSHD, scale 1/sqrt(D), bottom-right causal band.
IngestorSdpaGraphSpec decodeSpec(int64_t batch)
{
    return IngestorSdpaGraphSpec{hipdnn_frontend::DataType::BFLOAT16,
                                 /*headSize=*/128,
                                 /*queryHeads=*/32,
                                 /*kvHeads=*/8,
                                 SdpaMask::BOUNDS_BOTTOM_RIGHT,
                                 batch,
                                 /*seqQ=*/1,
                                 /*seqKv=*/64};
}

class IntegrationGpuGfx942AttentionUnified3dMetadataFill : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified3dMetadataFill()
        : MetadataFillFixture("gfx942-unified-3d-fill-")
    {
    }
};

class IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture : public MetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture()
        : MetadataFillFixture("gfx942-unified-3d-fill-capture-")
    {
    }
};

class IntegrationGpuGfx942AttentionUnified3dMetadataFillMultiDevice
    : public MultiDeviceMetadataFillFixture
{
protected:
    IntegrationGpuGfx942AttentionUnified3dMetadataFillMultiDevice()
        : MultiDeviceMetadataFillFixture("gfx942-unified-3d-fill-multi-device-")
    {
    }
};

} // namespace

TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFill,
       MatchesTheCpuReferenceWhenTheWorkspaceIsPoisonedBetweenExecutes)
{
    expectEveryExecuteWritesItsMetadata();
}

TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture, ReplaysWhileThePlanIsAlive)
{
    expectCapturedReplaysWhileThePlanIsAlive();
}

TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture,
       ReplaysAfterThePlanAndTheHandleAreDestroyed)
{
    expectCapturedReplaysSurviveThePlanAndTheHandle();
}

TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFillMultiDevice, EachDeviceRunsItsOwnPlan)
{
    expectEachDeviceRunsItsOwnPlan();
}

TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFillMultiDevice,
       TwoDevicesRunTheirOwnPlansInterleaved)
{
    expectTwoDevicesRunTheirOwnPlansInterleaved();
}

namespace
{

std::vector<FillCase> multiDeviceCases()
{
    return {{"Batch257", ENGINE, decodeSpec(257), hipStreamCaptureModeGlobal}};
}

std::vector<FillCase> reusedWorkspaceCases()
{
    return {
        {"Batch1", ENGINE, decodeSpec(1), hipStreamCaptureModeGlobal},
        {"Batch257", ENGINE, decodeSpec(257), hipStreamCaptureModeGlobal},
    };
}

std::vector<FillCase> captureCases()
{
    return {
        {"Batch1Global", ENGINE, decodeSpec(1), hipStreamCaptureModeGlobal},
        {"Batch1ThreadLocal", ENGINE, decodeSpec(1), hipStreamCaptureModeThreadLocal},
        {"Batch257Global", ENGINE, decodeSpec(257), hipStreamCaptureModeGlobal},
        {"Batch257ThreadLocal", ENGINE, decodeSpec(257), hipStreamCaptureModeThreadLocal},
    };
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified3dMetadataFill,
                         ::testing::ValuesIn(reusedWorkspaceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified3dMetadataFillMultiDevice,
                         ::testing::ValuesIn(multiDeviceCases()),
                         fillCaseName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture,
                         ::testing::ValuesIn(captureCases()),
                         fillCaseName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
