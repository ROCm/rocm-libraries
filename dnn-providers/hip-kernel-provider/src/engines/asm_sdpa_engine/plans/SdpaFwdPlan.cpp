// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "plans/SdpaFwdPlan.hpp"
#include "device/LaunchDeviceOrdinal.hpp"
#include "device/ScopedDevice.hpp"
#include "plans/SdpaFwdArgsBuilder.hpp"
#include "plans/SdpaFwdLaunchParams.hpp"
#include "plans/SdpaPlanUtils.hpp"

#include <hipdnn_plugin_sdk/PluginLogging.hpp>

namespace asm_sdpa_engine
{

SdpaFwdPlan::SdpaFwdPlan(CachedModule kernel, int deviceOrdinal, SdpaFwdParams params)
    : _kernel(std::move(kernel))
    , _deviceOrdinal(deviceOrdinal)
    , _params(std::move(params))
{
}

size_t SdpaFwdPlan::getWorkspaceSize(const Handle& /*handle*/) const
{
    // Forward-only kernel requires no workspace (uses 64KB LDS internally)
    return 0;
}

void SdpaFwdPlan::execute(const Handle& handle,
                          const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                          uint32_t numDeviceBuffers,
                          void* /*workspace*/) const
{
    // Build the packed kernel-argument struct (pure; no device calls).
    // Non-const: launchKernel takes a void* to the argument buffer.
    fmha_fwd_v3_args args = buildFwdKernelArgs(_params, deviceBuffers, numDeviceBuffers);

    // Attention scale — resolved at execute for runtime pass-by-value support.
    // Throws BAD_PARAM before the launch for a scale the kernel mishandles.
    args.scalar = plan_utils::resolveSupportedAttnScale(
        _params.attnScale, deviceBuffers, numDeviceBuffers, "SdpaFwdPlan::execute");
    const auto launchParams = computeFwdLaunchParams(_params);

    // The module belongs to the device the plan was built on; it has to be launched from
    // there, on a stream of that device.
    hip_kernel_provider::device::requireLaunchOnPlanDevice(
        _deviceOrdinal, handle.getStream(), "SdpaFwdPlan::execute");
    const hip_kernel_provider::device::ScopedDevice binding(_deviceOrdinal);
    if(!binding.bound())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "SdpaFwdPlan::execute: cannot make device "
                                                           + std::to_string(_deviceOrdinal)
                                                           + " current to launch SDPA forward");
    }

    if(!launchKernel("fwd",
                     _kernel->function(),
                     &args,
                     sizeof(args),
                     launchParams.gridDimX,
                     launchParams.gridDimY,
                     launchParams.gridDimZ,
                     launchParams.blockDimX,
                     handle.getStream()))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "SdpaFwdPlan::execute: hipModuleLaunchKernel failed for SDPA forward");
    }
}

} // namespace asm_sdpa_engine
