// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <map>
#include <mutex>
#include <string>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hipdnn_plugin_sdk::heuristics
{

/// @brief Resolves the stream's device and memoizes its runtime properties and supplemental facts.
///
/// Uses getDeviceFromStream() because default-stream tokens (null, hipStreamLegacy,
/// hipStreamPerThread) are not stream objects hipStreamGetDevice() can dereference.
inline const hipdnn_plugin_sdk::PredictionDevice& predictionDeviceProperties(hipStream_t stream)
{
    // -1 so a query that succeeds without writing the ordinal is caught, not device 0.
    hipDevice_t device = -1;
    const auto status = getDeviceFromStream(stream, &device);
    if(status != hipSuccess || device < 0)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "Cannot resolve prediction device from the execution stream: "
                                        + std::to_string(status) + ", device "
                                        + std::to_string(device));
    }
    static std::mutex s_mutex;
    static std::map<hipDevice_t, hipdnn_plugin_sdk::PredictionDevice> s_properties;
    const std::lock_guard<std::mutex> lock(s_mutex);
    if(const auto found = s_properties.find(device); found != s_properties.end())
    {
        return found->second;
    }
    return s_properties.emplace(device, hipdnn_plugin_sdk::queryPredictionDevice(device))
        .first->second;
}

/// @brief Resolves the stream's device and memoizes its `hipDeviceProp_t`.
///
/// Retained for source and ABI compatibility with callers expecting `const hipDeviceProp_t&`.
/// Callers that also need supplemental `hipDeviceGetAttribute` facts (XCD and physical CU counts)
/// should use `predictionDeviceProperties()`.
inline const hipDeviceProp_t& predictionDevice(hipStream_t stream)
{
    return predictionDeviceProperties(stream).properties;
}

} // namespace hipdnn_plugin_sdk::heuristics

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
