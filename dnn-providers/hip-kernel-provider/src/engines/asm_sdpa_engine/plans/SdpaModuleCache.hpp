// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "SdpaKernelUtils.hpp"
#include "compilation/ModuleCache.hpp"

#include <memory>
#include <string>

#include "engines/asm_sdpa_engine/asm/AsmKpackArchive.hpp"

namespace asm_sdpa_engine
{

// =============================================================================
// Cached kernel module loader
// =============================================================================
//
// Process-level cache for loaded kernel modules.  hipModuleLoad() is expensive
// (~97% of SDPA execution time in profiling), but the set of distinct .co files
// is small (bounded by CSV config count).  Each SdpaModuleCache instance maps
// (tocKey, arch, device ordinal, funcName) to shared_ptr<HipModuleGuard>: on the
// first call the kernel is extracted from the .kpack archive, loaded into HIP on
// that device, and cached; subsequent calls return the cached shared_ptr.  Modules
// are never unloaded until the cache is destroyed.
//
// The ordinal is in the key because a module belongs to the device it was loaded
// on: every device has its own HIP context, so two devices of one architecture
// must not share an entry.

using CachedModule = std::shared_ptr<HipModuleGuard>;

/// Produces the module for (tocKey, arch, funcName) on @p deviceOrdinal, or null when HIP
/// rejects the image.
using SdpaModuleLoader = CachedModule (*)(const std::string& tocKey,
                                          const std::string& arch,
                                          int deviceOrdinal,
                                          const char* funcName);

/// Extracts the code object from the arch's kpack archive and loads it on @p deviceOrdinal.
inline CachedModule loadSdpaModuleFromKpack(const std::string& tocKey,
                                            const std::string& arch,
                                            int deviceOrdinal,
                                            const char* funcName)
{
    auto& archive = asm_kernels::AsmKpackArchive::instance();
    const auto kernelData = archive.getKernel(tocKey, arch);
    auto loaded
        = loadKernelModuleFromMemory(kernelData.data, kernelData.size, funcName, deviceOrdinal);
    if(!loaded)
    {
        return nullptr;
    }
    return std::make_shared<HipModuleGuard>(std::move(*loaded));
}

/// The loader SdpaModuleCache::load calls: loadSdpaModuleFromKpack in the product.
/// FOR TESTS ONLY to replace, so a test can make load() return null (the path behind
/// SdpaFwdPlanBuilder::buildPlan's "failed to load SDPA kernel" error) or a stub module.
/// Swap it only while no other thread loads, and restore it before the test ends.
inline SdpaModuleLoader& sdpaModuleLoaderForTesting()
{
    static SdpaModuleLoader s_loader = &loadSdpaModuleFromKpack;
    return s_loader;
}

class SdpaModuleCache : public hip_kernel_provider::compilation::ModuleCache<SdpaModuleCache,
                                                                             CachedModule,
                                                                             const std::string&,
                                                                             const std::string&,
                                                                             int,
                                                                             const char*>
{
public:
    static std::string makeKey(const std::string& tocKey,
                               const std::string& arch,
                               int deviceOrdinal,
                               const char* funcName)
    {
        return arch + "/" + tocKey + "@" + std::to_string(deviceOrdinal) + "::" + funcName;
    }

    static CachedModule load(const std::string& tocKey,
                             const std::string& arch,
                             int deviceOrdinal,
                             const char* funcName)
    {
        return sdpaModuleLoaderForTesting()(tocKey, arch, deviceOrdinal, funcName);
    }
};

} // namespace asm_sdpa_engine
