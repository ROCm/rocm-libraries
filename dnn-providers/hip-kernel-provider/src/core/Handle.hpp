// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>

#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/PluginBaseTypes.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "Context.hpp"
#include "Settings.hpp"

#if defined(HIPDNN_GFX1250_SDPA_ALGORITHMS) || defined(HIPDNN_GFX1250_MATERIALIZED_SDPA)
#include <rocblas/rocblas.h>

#include "device/ScopedDevice.hpp"
#endif

namespace hip_kernel_provider::core
{
class ApplicabilityManager;
class Container;
}

/**
 * @brief HIP kernel provider plugin handle.
 *
 * Inherits from HipdnnEnginePluginHandle for opaque pointer compatibility.
 * Manages the HIP stream and plugin container.
 */
// NOLINTBEGIN
struct Handle : HipdnnEnginePluginHandle
{
public:
    Handle() = default;

    ~Handle() override = default;

    void setStream(hipStream_t stream)
    {
        _stream = stream;
    }

    hipStream_t getStream() const
    {
        return _stream;
    }

    std::shared_ptr<hip_kernel_provider::core::Container> container;

    // Defined in Handle.cpp to avoid circular dependency
    hip_kernel_provider::core::ApplicabilityManager& getEngineManager() const;

    void storeEngineDetailsDetachedBuffer(const void* ptr,
                                          std::unique_ptr<flatbuffers::DetachedBuffer> buffer)
    {
        HIPDNN_PLUGIN_LOG_INFO("Storing detached buffer at address: " << ptr);
        _engineDetailsBuffers[ptr] = std::move(buffer);
    }

    void removeEngineDetailsDetachedBuffer(const void* ptr)
    {
        HIPDNN_PLUGIN_LOG_INFO("Removing detached buffer at address: " << ptr);

        auto it = _engineDetailsBuffers.find(ptr);
        if(it != _engineDetailsBuffers.end())
        {
            _engineDetailsBuffers.erase(it);
        }
        else
        {
            HIPDNN_PLUGIN_LOG_WARN(
                "No detached buffer found at address: "
                << ptr
                << ". Could not remove engine "
                   "details. Ensure you "
                   "are using the same hipdnn handle you used for engine details creation");
        }
    }

#if defined(HIPDNN_GFX1250_SDPA_ALGORITHMS) || defined(HIPDNN_GFX1250_MATERIALIZED_SDPA)
    std::mutex& rocblasMutex() const
    {
        return _rocblasMutex;
    }

    rocblas_handle rocblasHandle(int deviceOrdinal = -1) const
    {
        int ordinal = deviceOrdinal;
        if(ordinal < 0)
        {
            if(hipGetDevice(&ordinal) != hipSuccess || ordinal < 0)
            {
                return nullptr;
            }
        }
        struct RocblasCache
        {
            std::unordered_map<int, rocblas_handle> handles;
            ~RocblasCache()
            {
                for(auto& [dev, handle] : handles)
                {
                    if(handle != nullptr)
                    {
                        const hip_kernel_provider::device::ScopedDevice bind(dev);
                        if(bind.bound())
                        {
                            static_cast<void>(rocblas_destroy_handle(handle));
                        }
                    }
                }
            }
        };
        const std::lock_guard<std::mutex> lock(_rocblasCacheMutex);
        if(!_rocblasState)
        {
            _rocblasState = std::make_shared<RocblasCache>();
        }
        auto& cache = *static_cast<RocblasCache*>(_rocblasState.get());
        if(const auto it = cache.handles.find(ordinal); it != cache.handles.end())
        {
            return it->second;
        }
        const hip_kernel_provider::device::ScopedDevice bind(ordinal);
        if(!bind.bound())
        {
            return nullptr;
        }
        rocblas_handle handle = nullptr;
        if(rocblas_create_handle(&handle) != rocblas_status_success)
        {
            return nullptr;
        }
        if(rocblas_set_math_mode(handle, rocblas_default_math) != rocblas_status_success
           || rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host) != rocblas_status_success
           || rocblas_set_workspace(handle, nullptr, 0) != rocblas_status_success)
        {
            static_cast<void>(rocblas_destroy_handle(handle));
            return nullptr;
        }
        rocblas_initialize();
        cache.handles.emplace(ordinal, handle);
        return handle;
    }
#endif

private:
    hipStream_t _stream = nullptr;
    std::unordered_map<const void*, std::unique_ptr<flatbuffers::DetachedBuffer>>
        _engineDetailsBuffers;
    mutable std::mutex _rocblasMutex;
    mutable std::mutex _rocblasCacheMutex;
    mutable std::shared_ptr<void> _rocblasState;
};

// NOLINTEND
