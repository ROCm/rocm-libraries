// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "plans/SdpaBwdPlan.hpp"
#include "device/LaunchDeviceOrdinal.hpp"
#include "device/ScopedDevice.hpp"
#include "plans/SdpaBwdArgsBuilder.hpp"
#include "plans/SdpaBwdLaunchParams.hpp"
#include "plans/SdpaKernelUtils.hpp"
#include "plans/SdpaPlanUtils.hpp"

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <string>
#include <utility>

namespace
{

// Zeroes the tensor at `base` that `plan` describes (planBhsdZero()).
hipError_t zeroStrided(void* base, const asm_sdpa_engine::StridedZeroPlan& plan, hipStream_t stream)
{
    const auto& [outer, middle, inner] = plan.loops;
    for(size_t i = 0; i < outer.extent; ++i)
    {
        for(size_t j = 0; j < middle.extent; ++j)
        {
            for(size_t k = 0; k < inner.extent; ++k)
            {
                void* region = static_cast<char*>(base) + i * outer.strideBytes
                               + j * middle.strideBytes + k * inner.strideBytes;
                const hipError_t err = hipMemset2DAsync(
                    region, plan.pitchBytes, 0, plan.widthBytes, plan.height, stream);
                if(err != hipSuccess)
                {
                    return err;
                }
            }
        }
    }
    return hipSuccess;
}

} // anonymous namespace

namespace asm_sdpa_engine
{

// =============================================================================
// Constructors
// =============================================================================

SdpaBwdPlan::SdpaBwdPlan(std::unique_ptr<SdpaBwdKernels> kernels,
                         bool hasPostKernel,
                         SdpaBwdParams params)
    : _kernels(std::move(kernels))
    , _hasPostKernel(hasPostKernel)
    , _params(std::move(params))
{
}

// =============================================================================
// getWorkspaceSize
// =============================================================================

size_t SdpaBwdPlan::getWorkspaceSize(const Handle& /*handle*/) const
{
    return sdpaBwdWorkspaceSize(_params.batchSize,
                                _params.numHeadsQ,
                                _params.seqLenQ,
                                _params.headDimQk,
                                _params.accumulatorType,
                                _hasPostKernel);
}

// =============================================================================
// execute — ODO, DQDKDV, then the post kernel when there is one
// =============================================================================

void SdpaBwdPlan::execute(const Handle& handle,
                          const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                          uint32_t numDeviceBuffers,
                          void* workspace) const
{
    // 1. Validate workspace.  getMaxWorkspaceSize() always reports a non-zero
    // size for backward SDPA, so a null workspace pointer here is a contract
    // violation by the caller.
    if(workspace == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "SdpaBwdPlan::execute: workspace is null but backward SDPA requires a non-zero "
            "workspace (see getMaxWorkspaceSize())");
    }

    // 2. Resolve tensor pointers. Throws HipdnnPluginException(INVALID_VALUE), naming the uid,
    // for an operand the caller supplied no buffer for.
    const auto bufferPtr = [&](int64_t uid) {
        return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
    };
    void* qPtr = bufferPtr(_params.qUid);
    void* kPtr = bufferPtr(_params.kUid);
    void* vPtr = bufferPtr(_params.vUid);
    void* oPtr = bufferPtr(_params.oUid);
    void* doPtr = bufferPtr(_params.doUid);
    void* lsePtr = bufferPtr(_params.statsUid);
    void* dqPtr = bufferPtr(_params.dqUid);
    void* dkPtr = bufferPtr(_params.dkUid);
    void* dvPtr = bufferPtr(_params.dvUid);

    // 3. Carve workspace into sub-buffers. Layout: D buffer | dq_acc, where
    // dq_acc exists only when a post kernel writes dQ from it.
    auto* dBufPtr = workspace;
    const size_t wsOffset
        = sdpaBwdDBufferSize(_params.batchSize, _params.numHeadsQ, _params.seqLenQ);
    const bool needPostProcessing = _hasPostKernel;
    void* dqAccPtr = needPostProcessing ? static_cast<char*>(workspace) + wsOffset : nullptr;

    // 4. Resolve attention scale at execute time (runtime pass-by-value support).
    // Throws BAD_PARAM before the first launch for a scale the kernels mishandle.
    const float resolvedScale = plan_utils::resolveSupportedAttnScale(
        _params.attnScale, deviceBuffers, numDeviceBuffers, "SdpaBwdPlan::execute");

    // 5. Build convenience args struct (mirrors AITER mha_bwd_args).
    // Byte-stride uint32 overflow was already rejected by isApplicable (A32)
    // or buildPlan (A16).
    const MhaBwdArgs mhaArgs = buildMhaBwdArgs(_params,
                                               resolvedScale,
                                               qPtr,
                                               kPtr,
                                               vPtr,
                                               oPtr,
                                               doPtr,
                                               lsePtr,
                                               dqPtr,
                                               dkPtr,
                                               dvPtr,
                                               dBufPtr,
                                               dqAccPtr,
                                               needPostProcessing);

    // 6. Launch kernels on the same stream, which orders them without
    // explicit barriers.
    auto stream = handle.getStream();

    // Resolved from the handle this call was given, not the one the plan was built under:
    // a plan may be executed under any handle, and its modules must be the ones loaded on
    // the device the launches run on.
    const int deviceOrdinal = hip_kernel_provider::device::launchDeviceOrdinal(stream);
    const SdpaBwdModules modules = _kernels->forOrdinal(deviceOrdinal);
    if(needPostProcessing && !modules.post)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "SdpaBwdPlan::execute: the plan has a post stage but no post kernel was resolved");
    }

    // A module has to be launched from the device it was loaded on.
    const hip_kernel_provider::device::ScopedDevice binding(deviceOrdinal);
    if(!binding.bound())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "SdpaBwdPlan::execute: cannot make device "
                                                           + std::to_string(deviceOrdinal)
                                                           + " current to launch SDPA backward");
    }

    // 7a. Build args and launch kernel 1: ODO
    auto odoArgs = buildOdoArgs(mhaArgs);

    const auto odoLaunch = computeBwdLaunchParams(_params, SdpaBwdStage::ODO);

    if(!launchKernel("SDPA backward ODO",
                     modules.odo->function(),
                     &odoArgs,
                     sizeof(odoArgs),
                     odoLaunch.gridDimX,
                     odoLaunch.gridDimY,
                     odoLaunch.gridDimZ,
                     odoLaunch.blockDimX,
                     stream))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "SdpaBwdPlan::execute: hipModuleLaunchKernel failed for SDPA backward ODO");
    }

    // 7b. Build args and launch kernel 2: DQDKDV
    auto dqdkdvArgs = buildDqdkdvArgs(mhaArgs, _params.dqdkdvTiles.ts, _params);

    const auto dqdkdvLaunch = computeBwdLaunchParams(_params, SdpaBwdStage::DQDKDV);

    // DQDKDV adds each K/V tile's dQ contribution atomically into what it
    // writes and does not zero it first; stale data there would corrupt dQ.
    // - dq_acc: AITER allocates it with workspace_alloc(..., zero_init=true)
    //   (mha_bwd.cu:595).
    // - dQ, when DQDKDV writes it directly (gfx942 A16): AITER's Python layer
    //   zeroes dQ before every ASM backward (aiter/ops/mha.py:2885-2886).
    hipError_t memsetErr = hipSuccess;
    const char* zeroed = nullptr;
    if(needPostProcessing)
    {
        zeroed = "dq_acc workspace";
        memsetErr = hipMemsetAsync(dqAccPtr,
                                   0,
                                   sdpaBwdDqAccLayout(_params.batchSize,
                                                      _params.numHeadsQ,
                                                      _params.seqLenQ,
                                                      _params.headDimQk,
                                                      _params.accumulatorType)
                                       .bytes,
                                   stream);
    }
    else
    {
        zeroed = "dQ output";
        memsetErr = zeroStrided(
            dqPtr,
            planBhsdZero({_params.batchSize, _params.numHeadsQ, _params.seqLenQ},
                         {_params.dqStrideBatch, _params.dqStrideHead, _params.dqStrideSeq},
                         _params.headDimQk,
                         K_BWD_BF16_SIZE),
            stream);
    }
    if(memsetErr != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("SdpaBwdPlan::execute: failed to zero the ") + zeroed
                + " before SDPA backward DQDKDV, error: " + hipGetErrorString(memsetErr));
    }

    if(!launchKernel("SDPA backward DQDKDV",
                     modules.dqdkdv->function(),
                     &dqdkdvArgs,
                     sizeof(dqdkdvArgs),
                     dqdkdvLaunch.gridDimX,
                     dqdkdvLaunch.gridDimY,
                     dqdkdvLaunch.gridDimZ,
                     dqdkdvLaunch.blockDimX,
                     stream))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "SdpaBwdPlan::execute: hipModuleLaunchKernel failed for SDPA backward DQDKDV");
    }

    // 7c. Post kernel: DQ_CONVERT (A32) or DQ_SHUFFLE (gfx950 A16) writes dQ
    // from dq_acc (AITER mha_bwd.cu:752-759).
    if(needPostProcessing)
    {
        auto postArgs = buildPostArgs(mhaArgs);

        const auto postLaunch = computeBwdLaunchParams(_params, SdpaBwdStage::POST);

        if(!launchKernel("SDPA backward post",
                         (*modules.post)->function(),
                         &postArgs,
                         sizeof(postArgs),
                         postLaunch.gridDimX,
                         postLaunch.gridDimY,
                         postLaunch.gridDimZ,
                         postLaunch.blockDimX,
                         stream))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "SdpaBwdPlan::execute: hipModuleLaunchKernel failed for the SDPA backward post "
                "kernel");
        }
    }
}

} // namespace asm_sdpa_engine
