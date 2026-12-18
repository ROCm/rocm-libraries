// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hip_kernel_provider::compilation
{

class IRunnableKernel
{
public:
    virtual ~IRunnableKernel() = default;

    virtual void setBlockSize(unsigned int x, unsigned int y, unsigned int z) = 0;
    virtual void setGridSize(unsigned int x, unsigned int y, unsigned int z) = 0;
    virtual void setSharedMemBytes(unsigned int bytes) = 0;

    /// Launch with the grid and block sizes set. A launch with more than
    /// LAUNCH_AXIS_ITEM_LIMIT work-items (grid x block) or an empty block on any axis throws
    /// HipdnnPluginException with status BAD_PARAM before any HIP call (see LaunchLimits.hpp).
    template <typename... Args>
    void launch(hipStream_t stream, Args&&... args) const
    {
        std::array<void*, sizeof...(Args)> kernelParams
            = {const_cast<void*>(static_cast<const void*>(&args))...};
        launchImpl(stream, kernelParams.data());
    }

    /// Launch with an already-built argument array: one pointer per kernel argument, in
    /// ABI order, as hipModuleLaunchKernel takes it. For a caller whose argument list is
    /// data rather than a fixed signature. The limits are those of `launch`.
    void launchWithParams(hipStream_t stream, void** kernelParams) const
    {
        launchImpl(stream, kernelParams);
    }

    /// Launch with an already-built argument array on a grid given for this launch only: the
    /// kernel's own grid (setGridSize) is neither read nor changed, so launches with different
    /// grids may run concurrently on one kernel. Block size, LDS and limits as for `launch`.
    void launchWithParamsOnGrid(hipStream_t stream,
                                void** kernelParams,
                                unsigned int gridX,
                                unsigned int gridY,
                                unsigned int gridZ) const
    {
        launchOnGridImpl(stream, kernelParams, gridX, gridY, gridZ);
    }

protected:
    virtual void launchImpl(hipStream_t stream, void** kernelParams) const = 0;

    /// Kernels that cannot launch on a per-launch grid keep this default, which refuses.
    virtual void launchOnGridImpl(hipStream_t /*stream*/,
                                  void** /*kernelParams*/,
                                  unsigned int /*gridX*/,
                                  unsigned int /*gridY*/,
                                  unsigned int /*gridZ*/) const
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "this kernel does not launch on a per-launch grid");
    }
};

} // namespace hip_kernel_provider::compilation
