// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <string>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hip_kernel_provider::device
{

/// The ordinal a launch on @p stream will run on.
///
/// Deliberately the same rule HandleDeviceResolver::deviceId applies at plan build: a
/// concrete stream names its own device, and anything else -- a default token, a query
/// that fails, a runtime that reports hipSuccess without writing the out-parameter --
/// falls through to the current device. Resolving a launch by a stricter rule than the
/// one that built the plan would let a plan build and then refuse every execute.
///
/// Seeded to -1 and negatives rejected: at 0 an unwritten out-parameter reads as device
/// zero and goes unseen on a single-device host.
inline int launchDeviceOrdinal(hipStream_t stream)
{
    int deviceOrdinal = -1;
    if(!hipdnn_plugin_sdk::isDefaultStream(stream)
       && hipdnn_plugin_sdk::getDeviceFromStream(stream, &deviceOrdinal) == hipSuccess
       && deviceOrdinal >= 0)
    {
        return deviceOrdinal;
    }

    deviceOrdinal = -1;
    const hipError_t status = hipGetDevice(&deviceOrdinal);
    if(status != hipSuccess || deviceOrdinal < 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "cannot resolve the device to launch on from the handle's stream: "
                + std::string(hipGetErrorString(status)) + ", ordinal "
                + std::to_string(deviceOrdinal));
    }
    return deviceOrdinal;
}

/// Refuses a launch on @p stream unless it runs on @p planOrdinal, the device a plan
/// loaded its modules on at build.
///
/// A module belongs to the device it was loaded on, so a plan is bound to its build
/// device. The backend already refuses a handle on another device than the plan's
/// (validateExecutionDevice); this keeps a direct plugin caller from launching a
/// module in another device's context. The launch device is resolved by the rule plan
/// build used, so any handle on the build device passes, the one that built it included.
///
/// @param subject Names the plan in the failure message.
/// @throws HipdnnPluginException with INVALID_VALUE when the stream is on another device.
inline void requireLaunchOnPlanDevice(int planOrdinal, hipStream_t stream, const char* subject)
{
    const int launchOrdinal = launchDeviceOrdinal(stream);
    if(launchOrdinal != planOrdinal)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            std::string(subject) + ": the plan was built on device " + std::to_string(planOrdinal)
                + " but is being executed on device " + std::to_string(launchOrdinal)
                + "; build a plan under a handle on the device it executes on");
    }
}

} // namespace hip_kernel_provider::device
