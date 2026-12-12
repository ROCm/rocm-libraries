// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "engines/asm_sdpa_engine/asm/AsmKpackArchive.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaKernelUtils.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaModuleCache.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace asm_sdpa_engine
{

/// The directory holding the per-arch SDPA kpack archives: the build-tree copy, or the
/// installed one relative to the test executable when the build tree is absent (as in
/// TheRock CI, which runs the tests from an install prefix).
inline std::string sdpaKpackDir()
{
    if(std::error_code ec; std::filesystem::is_directory(ASM_KPACK_TEST_DIR, ec))
    {
        return ASM_KPACK_TEST_DIR;
    }
    //   <prefix>/bin/<exe> -> <prefix>/<ASM_KPACK_INSTALL_DIR>
    if(const std::string_view installDir{ASM_KPACK_INSTALL_DIR}; !installDir.empty())
    {
        const auto candidate = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / ".."
                               / std::string(installDir);
        if(std::error_code ec; std::filesystem::is_directory(candidate, ec))
        {
            return candidate.string();
        }
    }
    // The build-tree path, so a missing archive is reported where it was expected.
    return ASM_KPACK_TEST_DIR;
}

/// Whether the SDPA kpack archive for @p arch is present under sdpaKpackDir().
inline bool sdpaArchiveAvailable(const std::string& arch)
{
    const auto path = std::filesystem::path(sdpaKpackDir()) / arch
                      / ("hip_kernel_provider_sdpa_" + arch + ".kpack");
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

/// An SdpaModuleLoader that extracts the code object from the archives under
/// sdpaKpackDir() rather than beside the plugin. The unit tests link the provider
/// statically, so the engine's own AsmKpackArchive::instance() looks beside the test
/// executable, where no archive is installed.
inline CachedModule loadSdpaModuleFromTestArchive(const std::string& tocKey,
                                                  const std::string& arch,
                                                  int deviceOrdinal,
                                                  const char* funcName)
{
    static asm_kernels::AsmKpackArchive s_archive{std::filesystem::path(sdpaKpackDir())};
    const auto kernelData = s_archive.getKernel(tocKey, arch);
    auto loaded
        = loadKernelModuleFromMemory(kernelData.data, kernelData.size, funcName, deviceOrdinal);
    if(!loaded)
    {
        return nullptr;
    }
    return std::make_shared<HipModuleGuard>(std::move(*loaded));
}

/// Routes SdpaModuleCache::load through loadSdpaModuleFromTestArchive while in scope.
class ScopedSdpaTestArchive
{
public:
    ScopedSdpaTestArchive()
        : _previous(std::exchange(sdpaModuleLoaderForTesting(), &loadSdpaModuleFromTestArchive))
    {
    }
    ~ScopedSdpaTestArchive()
    {
        sdpaModuleLoaderForTesting() = _previous;
    }
    ScopedSdpaTestArchive(const ScopedSdpaTestArchive&) = delete;
    ScopedSdpaTestArchive& operator=(const ScopedSdpaTestArchive&) = delete;
    ScopedSdpaTestArchive(ScopedSdpaTestArchive&&) = delete;
    ScopedSdpaTestArchive& operator=(ScopedSdpaTestArchive&&) = delete;

private:
    SdpaModuleLoader _previous;
};

} // namespace asm_sdpa_engine
