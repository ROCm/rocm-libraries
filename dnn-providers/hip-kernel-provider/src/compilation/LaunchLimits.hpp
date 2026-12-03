// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <string>

#include <hipdnn_plugin_sdk/PluginException.hpp>

/**
 * @file LaunchLimits.hpp
 * @brief The limit HIP puts on one launch axis, shared by the matchers that decline a grid
 *        past it and the launches that refuse one.
 */
namespace hip_kernel_provider::compilation
{

/// The most work-items one launch axis holds: HIP rejects a launch whose workgroups times
/// workgroup size on any axis passes the dispatch packet's 32-bit grid size.
inline constexpr int64_t LAUNCH_AXIS_ITEM_LIMIT = 4294967295LL;

/// Whether @p workgroups workgroups of @p threads work-items each fit one launch axis.
inline bool launchAxisFits(int64_t workgroups, int64_t threads)
{
    return workgroups >= 0 && threads > 0 && workgroups <= LAUNCH_AXIS_ITEM_LIMIT / threads;
}

/// Throws BAD_PARAM unless @p grid workgroups of @p block work-items fit launch axis
/// @p axis. HIP refuses a launch past the limit with a bare "invalid argument"; this names
/// the kernel and the axis instead.
inline void requireLaunchAxisFits(const std::string& kernelName,
                                  char axis,
                                  unsigned int grid,
                                  unsigned int block)
{
    if(!launchAxisFits(grid, block))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "kernel '" + kernelName + "' launch does not fit one launch axis (at most "
                + std::to_string(LAUNCH_AXIS_ITEM_LIMIT) + " work-items, non-empty block): axis "
                + axis + ", grid " + std::to_string(grid) + " x block " + std::to_string(block));
    }
}

} // namespace hip_kernel_provider::compilation
