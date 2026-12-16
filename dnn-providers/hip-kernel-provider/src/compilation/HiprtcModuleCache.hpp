// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "ModuleCache.hpp"
#include "Program.hpp"
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hip_kernel_provider::compilation
{

/// HIPRTC binaries by (kernel file, compile options). A binary is compiled for the
/// architecture its options name and touches no device, so one entry serves every
/// device of that architecture.
class HiprtcBinaryCache : public ModuleCache<HiprtcBinaryCache,
                                             Program::Binary,
                                             const std::string&,
                                             const std::vector<std::string>&>
{
public:
    static std::string makeKey(const std::string& kernelFileName,
                               const std::vector<std::string>& options)
    {
        std::string key(kernelFileName);

        for(const std::string& option : options)
        {
            key.append("::");
            key.append(option);
        }

        return key;
    }

    static Program::Binary load(const std::string& kernelFileName,
                                const std::vector<std::string>& options)
    {
        try
        {
            return Program::compileBinary(kernelFileName, options);
        }
        catch(hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            lastLoadFailure() = error;
            return nullptr;
        }
    }

    /// Why the last load() on this thread returned null, so a caller can report the failure
    /// without building the program a second time. load() runs on the thread that called
    /// getOrLoad(), so this is that call's failure.
    static std::optional<hipdnn_plugin_sdk::HipdnnPluginException>& lastLoadFailure()
    {
        thread_local std::optional<hipdnn_plugin_sdk::HipdnnPluginException> s_failure;
        return s_failure;
    }
};

/// Loaded programs by (kernel file, compile options, device ordinal).
///
/// The ordinal is in the key because a module belongs to the device it was loaded on:
/// every device has its own HIP context, so two devices of one architecture must not
/// share an entry. Each load compiles nothing new -- the binary comes from
/// binaryCache(), shared across devices.
class HiprtcModuleCache : public ModuleCache<HiprtcModuleCache,
                                             std::shared_ptr<Program>,
                                             const std::string&,
                                             const std::vector<std::string>&,
                                             int>
{
public:
    static std::string makeKey(const std::string& kernelFileName,
                               const std::vector<std::string>& options,
                               int deviceOrdinal)
    {
        return HiprtcBinaryCache::makeKey(kernelFileName, options) + "@"
               + std::to_string(deviceOrdinal);
    }

    static std::shared_ptr<Program> load(const std::string& kernelFileName,
                                         const std::vector<std::string>& options,
                                         int deviceOrdinal)
    {
        const auto binary = binaryCache().getOrLoad(kernelFileName, options);
        if(binary == nullptr)
        {
            return nullptr;
        }

        try
        {
            return std::make_shared<Program>(kernelFileName, binary, deviceOrdinal);
        }
        catch(hipdnn_plugin_sdk::HipdnnPluginException&)
        {
            return nullptr;
        }
    }

    /// Process-lifetime: binaries are device-independent, so every module cache shares one.
    static HiprtcBinaryCache& binaryCache()
    {
        static HiprtcBinaryCache s_cache;
        return s_cache;
    }
};

} // namespace hip_kernel_provider::compilation
