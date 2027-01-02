// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "CodeObjectCache.hpp"
#include "ModuleCache.hpp"
#include "Program.hpp"
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hip_kernel_provider::compilation
{

/// HIPRTC binaries by (kernel file, options, compiler environment). A binary targets the
/// architecture its options name and touches no device, so one entry serves every
/// device of that architecture.
class HiprtcBinaryCache : public ModuleCache<HiprtcBinaryCache,
                                             Program::Binary,
                                             const std::string&,
                                             const std::vector<std::string>&>
{
public:
    static std::optional<std::string> makeKey(const std::string& kernelFileName,
                                              const std::vector<std::string>& options)
    {
        return hiprtcBinaryKey(kernelFileName, options);
    }

    static Program::Binary load(const std::string& kernelFileName,
                                const std::vector<std::string>& options)
    {
        try
        {
            return Program::compileBinary(kernelFileName, options);
        }
        catch(hipdnn_plugin_sdk::HipdnnPluginException&)
        {
            return nullptr;
        }
    }
};

/// Loaded programs by (binary key, device ordinal).
///
/// The ordinal is in the key because a module belongs to the device it was loaded on:
/// every device has its own HIP context, so two devices of one architecture must not
/// share an entry. A second device of the same architecture still avoids recompiling:
/// the code object comes from the backend cache when callbacks are installed, or from
/// binaryCache() otherwise.
class HiprtcModuleCache : public ModuleCache<HiprtcModuleCache,
                                             std::shared_ptr<Program>,
                                             const std::string&,
                                             const std::vector<std::string>&,
                                             int>
{
public:
    static std::optional<std::string> makeKey(const std::string& kernelFileName,
                                              const std::vector<std::string>& options,
                                              int deviceOrdinal)
    {
        auto key = HiprtcBinaryCache::makeKey(kernelFileName, options);
        if(key)
        {
            key->append(std::to_string(deviceOrdinal));
        }
        return key;
    }

    /// Loads through the backend cache (CodeObjectCache.hpp) when callbacks are installed,
    /// else through binaryCache() so standalone callers still compile once across devices;
    /// the per-device module stays in front of whichever path served the binary.
    static std::shared_ptr<Program> load(const std::string& kernelFileName,
                                         const std::vector<std::string>& options,
                                         int deviceOrdinal)
    {
        if(hipdnn_plugin_sdk::plugin_cache::available())
        {
            try
            {
                return loadProgram(kernelFileName, options, deviceOrdinal);
            }
            catch(hipdnn_plugin_sdk::HipdnnPluginException&)
            {
                return nullptr;
            }
        }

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

    /// Standalone fallback when backend cache callbacks are not installed; process-lifetime
    /// because binaries are device-independent, so every module cache shares one.
    static HiprtcBinaryCache& binaryCache()
    {
        static HiprtcBinaryCache s_cache;
        return s_cache;
    }
};

} // namespace hip_kernel_provider::compilation
