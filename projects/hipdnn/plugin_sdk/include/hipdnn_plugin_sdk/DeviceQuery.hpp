// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

/**
 * @file DeviceQuery.hpp
 * @brief Plugin-side HIP device queries shared across plugins so each does not
 * maintain its own implementation.
 *
 * getDeviceArch returns the RAW gcnArchName (e.g. "gfx942:sramecc+:xnack-"),
 * suffix intact. Match against it with hipdnn_plugin_sdk::archMatches
 * (ArchMatch.hpp) rather than string-comparing directly, so the ':' feature
 * suffix is handled consistently.
 */

#include <string>

#include <hip/hip_runtime.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace hipdnn_plugin_sdk
{

/// @brief Whether a stream token is relative to the calling thread's current device.
inline bool isDefaultStream(hipStream_t stream)
{
    return stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
}

/// @brief Query the live current device for default tokens, or a concrete stream's owner.
/// Returns the HIP query status without changing the caller's output policy.
inline hipError_t getDeviceFromStream(hipStream_t stream, hipDevice_t* deviceId)
{
    if(isDefaultStream(stream))
    {
        return hipGetDevice(deviceId);
    }
    return hipStreamGetDevice(stream, deviceId);
}

/// @brief Raw gcnArchName (suffix intact) of the device backing the given HIP
/// stream. Default tokens resolve the calling thread's live current device;
/// concrete streams resolve their owning device. Match the result with archMatches().
/// @throws HipdnnPluginException on HIP failure.
inline std::string getDeviceArch(hipStream_t stream)
{
    hipDevice_t deviceId = -1;
    auto status = getDeviceFromStream(stream, &deviceId);
    if(status != hipSuccess)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "Stream device query failed: " + std::to_string(status));
    }
    hipDeviceProp_t props;
    status = hipGetDeviceProperties(&props, deviceId);
    if(status != hipSuccess)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "hipGetDeviceProperties failed: " + std::to_string(status));
    }
    return {props.gcnArchName};
}

/// @brief Number of XCCs/XCDs in @p deviceId's active compute partition, or 0 if unsupported.
inline int queryDeviceXcdCount(hipDevice_t deviceId) noexcept
{
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
    int value = 0;
    const hipError_t status
        = hipDeviceGetAttribute(&value, hipDeviceAttributeNumberOfXccs, deviceId);
    if(status == hipSuccess)
    {
        return value > 0 ? value : 0;
    }
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
#else
    static_cast<void>(deviceId);
#endif
    return 0;
}

/// @brief Physical compute-unit count of @p deviceId, or 0 if unsupported.
///
/// Queries the device's physical multiprocessor count, which can differ from
/// `hipDeviceProp_t::multiProcessorCount` when cooperative-launch limits or CU masking
/// (`ROC_GLOBAL_CU_MASK`) restrict `multiProcessorCount`.
inline int queryDevicePhysicalCuCount(hipDevice_t deviceId) noexcept
{
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
    int value = 0;
    const hipError_t status
        = hipDeviceGetAttribute(&value, hipDeviceAttributePhysicalMultiProcessorCount, deviceId);
    if(status == hipSuccess)
    {
        return value > 0 ? value : 0;
    }
    static_cast<void>(hipGetLastError());
    static_cast<void>(hipExtGetLastError());
#else
    static_cast<void>(deviceId);
#endif
    return 0;
}

/// @brief Runtime HIP device properties plus supplemental `hipDeviceGetAttribute` facts.
///
/// Holds `hipDeviceProp_t` by composition rather than inheritance so callers cannot silently
/// slice `xcdCount` or `physicalMultiProcessorCount` through an implicit upcast.
struct PredictionDevice
{
    hipDeviceProp_t properties{};
    int xcdCount = 0; ///< Active compute-partition XCC/XCD count; 0 if unresolved.
    int physicalMultiProcessorCount = 0; ///< Physical CU count; 0 if unresolved.
};

/// @brief Queries `hipDeviceProp_t` and supplemental `hipDeviceGetAttribute` facts for @p deviceId.
/// @throws HipdnnPluginException if `hipGetDeviceProperties` fails.
inline PredictionDevice queryPredictionDevice(hipDevice_t deviceId)
{
    PredictionDevice queried{};
    if(hipGetDeviceProperties(&queried.properties, deviceId) != hipSuccess)
    {
        static_cast<void>(hipGetLastError());
        static_cast<void>(hipExtGetLastError());
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "Cannot query prediction device properties");
    }
    queried.xcdCount = queryDeviceXcdCount(deviceId);
    queried.physicalMultiProcessorCount = queryDevicePhysicalCuCount(deviceId);
    return queried;
}

} // namespace hipdnn_plugin_sdk
