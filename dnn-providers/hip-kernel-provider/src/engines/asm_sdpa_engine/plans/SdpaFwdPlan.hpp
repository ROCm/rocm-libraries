// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>

#include "SdpaFwdParams.hpp"
#include "SdpaModuleCache.hpp"
#include "core/Handle.hpp"

#include <memory>

namespace asm_sdpa_engine
{

/**
* @brief SDPA forward kernel plan.
*/
class SdpaFwdPlan : public hipdnn_plugin_sdk::IPlan<Handle>
{
public:
    /**
     * @brief Construct a plan with kernel module and precomputed metadata.
     *
     * @param deviceOrdinal The device @p kernel was loaded on. The plan executes only on
     *                      that device and refuses a stream from another one.
     */
    SdpaFwdPlan(CachedModule kernel, int deviceOrdinal, SdpaFwdParams params);

    ~SdpaFwdPlan() override = default;

    // Delete copy operations (resource ownership)
    SdpaFwdPlan(const SdpaFwdPlan&) = delete;
    SdpaFwdPlan& operator=(const SdpaFwdPlan&) = delete;

    // Move operations (defaulted — HipModuleGuard handles resource cleanup)
    SdpaFwdPlan(SdpaFwdPlan&&) noexcept = default;
    SdpaFwdPlan& operator=(SdpaFwdPlan&&) noexcept = default;

    size_t getWorkspaceSize(const Handle& handle) const override;

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t numDeviceBuffers,
                 void* workspace = nullptr) const override;

private:
    CachedModule _kernel;
    int _deviceOrdinal;
    SdpaFwdParams _params;
};

} // namespace asm_sdpa_engine
