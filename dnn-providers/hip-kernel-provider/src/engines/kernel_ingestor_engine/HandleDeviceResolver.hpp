// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <mutex>
#include <string>
#include <unordered_map>

#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>

#include "core/Handle.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Resolves a call's device from the stream its handle carries; a handle can be
/// rebound between calls, so this reads per call rather than caching per-thread.
/// Successful device-property queries are cached for this resolver's lifetime.
class HandleDeviceResolver : public hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>
{
public:
    hipdnn_plugin_sdk::ingestor::DeviceId deviceId(const Handle& handle) const override
    {
        // Seeded to -1, not 0: some HIP runtimes return hipSuccess from hipStreamGetDevice
        // without writing the out-parameter. At 0 that goes unseen -- every stream resolves
        // to device 0 and looks right on a single-device machine.
        int deviceId = -1;

        // Default stream tokens are relative to the live current device.
        const auto stream = handle.getStream();
        if(!hipdnn_plugin_sdk::isDefaultStream(stream))
        {
            if(queryStreamDevice(stream, &deviceId) == hipSuccess && deviceId >= 0)
            {
                return deviceId;
            }
        }

        if(queryCurrentDevice(&deviceId) != hipSuccess)
        {
            return hipdnn_plugin_sdk::ingestor::NO_DEVICE;
        }
        return deviceId;
    }

    const hipdnn_plugin_sdk::ingestor::DeviceProperties&
        deviceProperties(hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const override
    {
        // MatchContext binds properties before any matcher runs.
        if(deviceId == hipdnn_plugin_sdk::ingestor::NO_DEVICE)
        {
            static const hipdnn_plugin_sdk::ingestor::DeviceProperties s_noDevice{};
            return s_noDevice;
        }

        const std::lock_guard<std::mutex> lock(_mutex);

        const auto it = _properties.find(deviceId);
        if(it != _properties.end())
        {
            return it->second;
        }

        hipDeviceProp_t properties{};
        const auto status = queryDeviceProperties(&properties, deviceId);
        if(status != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hipGetDeviceProperties failed for device " + std::to_string(deviceId) + ": "
                    + hipGetErrorString(status));
        }

        // Memory, compute, cache and partition facts tell apart boards and partition modes
        // sharing an arch (e.g. MI300X/MI325X/MI308X, SPX/CPX), which a UHD needs.
        hipdnn_plugin_sdk::ingestor::DeviceProperties resolved;
        resolved.gcnArchName = properties.gcnArchName;
        resolved.warpSize = properties.warpSize;
        resolved.multiProcessorCount = properties.multiProcessorCount;
        resolved.totalGlobalMem = properties.totalGlobalMem;
        resolved.memoryBusWidth = properties.memoryBusWidth;
        resolved.memoryClockRate = properties.memoryClockRate;
        resolved.sharedMemPerBlock = properties.sharedMemPerBlock;
        resolved.clockRate = properties.clockRate;
        resolved.l2CacheSize = properties.l2CacheSize;
        resolved.regsPerBlock = properties.regsPerBlock;
        const int queriedXccs = queryXcdCount(deviceId);
        resolved.xcdCount = queriedXccs > 0 ? queriedXccs : 0;
        const int queriedPhysicalCus = queryPhysicalCuCount(deviceId);
        resolved.physicalMultiProcessorCount = queriedPhysicalCus > 0 ? queriedPhysicalCus : 0;

        return _properties.emplace(deviceId, std::move(resolved)).first->second;
    }

protected:
    /// Test seam: lets a test model a runtime that reports success without an ordinal.
    virtual hipError_t queryStreamDevice(hipStream_t stream, int* deviceId) const
    {
        return hipdnn_plugin_sdk::getDeviceFromStream(stream, deviceId);
    }

    /// Test seam: lets a test pin the fallthrough ordinal without owning a device.
    virtual hipError_t queryCurrentDevice(int* deviceId) const
    {
        return hipGetDevice(deviceId);
    }

    /// Test seam: lets a test supply properties for devices this machine lacks.
    virtual hipError_t queryDeviceProperties(hipDeviceProp_t* properties,
                                             hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const
    {
        return hipGetDeviceProperties(properties, deviceId);
    }

    /// Test seam: lets a test supply XCD count without real hardware.
    virtual int queryXcdCount(hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const
    {
        return hipdnn_plugin_sdk::queryDeviceXcdCount(deviceId);
    }

    /// Test seam: lets a test supply physical CU count without real hardware.
    virtual int queryPhysicalCuCount(hipdnn_plugin_sdk::ingestor::DeviceId deviceId) const
    {
        return hipdnn_plugin_sdk::queryDevicePhysicalCuCount(deviceId);
    }

private:
    mutable std::mutex _mutex;
    mutable std::unordered_map<hipdnn_plugin_sdk::ingestor::DeviceId,
                               hipdnn_plugin_sdk::ingestor::DeviceProperties>
        _properties;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
