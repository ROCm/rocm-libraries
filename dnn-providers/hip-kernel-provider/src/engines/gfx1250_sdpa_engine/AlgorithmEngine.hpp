// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>
#include <memory>
#include <vector>

#include "core/Handle.hpp"
#include "device/IDevicePropertyProvider.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{

inline constexpr const char* SPLIT_KV_ENGINE_NAME = "hipkernel:gfx1250_sdpa_split_kv";
inline constexpr const char* GROUPED_BACKWARD_ENGINE_NAME = "hipkernel:gfx1250_sdpa_grouped_bwd";

enum class Direction
{
    FORWARD,
    BACKWARD,
};

std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>>
    makeEngine(Direction direction, const device::IDevicePropertyProvider& properties);

void orderApplicableSdpa(const Handle& handle,
                         const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                         std::vector<int64_t>& ids);

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
