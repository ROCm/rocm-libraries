// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CodeObjectCache.hpp"
#include "device/ScopedDevice.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <cctype>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::compilation
{

CodeObjectCacheCounters& codeObjectCacheCounters()
{
    static CodeObjectCacheCounters s_counters;
    return s_counters;
}

std::optional<std::string_view> offloadTarget(const std::vector<std::string>& options)
{
    constexpr std::string_view OFFLOAD_ARCH = "--offload-arch=";
    for(const auto& option : options)
    {
        if(std::string_view(option).substr(0, OFFLOAD_ARCH.size()) == OFFLOAD_ARCH)
        {
            return std::string_view(option).substr(OFFLOAD_ARCH.size());
        }
    }
    return std::nullopt;
}

namespace
{

bool startsWith(std::string_view text, std::string_view prefix) noexcept
{
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

bool isDebugOrSaveTempsToken(std::string_view token) noexcept
{
    if(token == "-g" || token == "-g1" || token == "-g2" || token == "-g3" || token == "-gmlt"
       || token == "-glldb" || token == "-gfull" || token == "-gsce" || token == "--gpu-debug"
       || token == "-fdebug-info-for-profiling" || token == "--gpu-rdc" || token == "-fgpu-rdc")
    {
        return true;
    }
    if(token == "-g0" || token == "-gno-record-gcc-switches" || token == "-fno-gpu-rdc"
       || token == "-fno-debug-info-for-profiling")
    {
        return false;
    }
    return startsWith(token, "-ggdb") || startsWith(token, "-gdwarf") || startsWith(token, "-gline")
           || startsWith(token, "-gcolumn") || startsWith(token, "-gsplit-dwarf")
           || startsWith(token, "-save-temps") || startsWith(token, "--save-temps");
}

bool envStringHasDebugOrSaveTemps(std::string_view value) noexcept
{
    size_t i = 0;
    while(i < value.size())
    {
        while(i < value.size() && std::isspace(static_cast<unsigned char>(value[i])) != 0)
        {
            ++i;
        }
        const size_t start = i;
        while(i < value.size() && std::isspace(static_cast<unsigned char>(value[i])) == 0)
        {
            ++i;
        }
        if(start < i && isDebugOrSaveTempsToken(value.substr(start, i - start)))
        {
            return true;
        }
    }
    return false;
}

} // namespace

bool embedsPerCompilePath(const std::vector<std::string>& options)
{
    for(const auto& option : options)
    {
        if(isDebugOrSaveTempsToken(option))
        {
            return true;
        }
    }
    using hipdnn_data_sdk::utilities::getSecureEnv;
    return !getSecureEnv("AMD_COMGR_SAVE_LLVM_TEMPS").empty()
           || envStringHasDebugOrSaveTemps(getSecureEnv("HIPRTC_COMPILE_OPTIONS_APPEND"))
           || envStringHasDebugOrSaveTemps(getSecureEnv("AMD_COMGR_DRIVER_OPTIONS_APPEND"));
}

std::vector<uint8_t> codeObjectKey(std::string_view targetId,
                                   const std::vector<std::string>& options,
                                   std::string_view programName,
                                   const ProgramSources& sources)
{
    using hipdnn_data_sdk::utilities::sha256;

    hipdnn_data_sdk::utilities::cache::CacheKeyBuilder builder(K_CODE_OBJECT_KEY_TAG);
    builder.addString(targetId);
    builder.addUnsigned(options.size());
    for(const auto& option : options)
    {
        builder.addString(option);
    }
    builder.addString(programName);
    builder.addDigest(sha256(sources.source));
    builder.addUnsigned(sources.headers.size());
    for(const auto& header : sources.headers)
    {
        builder.addString(header.name).addDigest(sha256(header.text));
    }
    return builder.take();
}

std::shared_ptr<Program> loadProgram(const std::string& programName,
                                     const std::vector<std::string>& options,
                                     int deviceOrdinal)
{
    const auto sources = loadProgramSources(programName);
    bool compileRan = false;
    return loadThroughCodeObjectCache<Program>(
        programName,
        [&]() -> std::optional<std::vector<uint8_t>> {
            if(embedsPerCompilePath(options))
            {
                return std::nullopt;
            }
            const auto targetId = offloadTarget(options);
            if(!targetId.has_value())
            {
                return std::nullopt;
            }
            return codeObjectKey(*targetId, options, programName, sources);
        },
        [&] {
            compileRan = true;
            return Program::compile(programName, sources, options);
        },
        [&](std::vector<char> codeObject) {
            const bool hadPriorHipError = (hipPeekAtLastError() != hipSuccess);
            try
            {
                return std::make_shared<Program>(
                    programName,
                    std::make_shared<const std::vector<char>>(std::move(codeObject)),
                    deviceOrdinal);
            }
            catch(const DeviceBindException&)
            {
                throw;
            }
            catch(...)
            {
                // Recovering from a bad cached entry swallows the exception and recompiles, so do
                // not leave a sticky HIP error in hipGetLastError()/hipExtGetLastError().
                if(!compileRan && !hadPriorHipError)
                {
                    (void)hipGetLastError();
                    (void)hipExtGetLastError();
                }
                throw;
            }
        });
}

std::shared_ptr<Program> loadProgram(const std::string& programName,
                                     const std::vector<std::string>& options)
{
    return loadProgram(programName, options, device::currentDeviceOrdinal());
}

} // namespace hip_kernel_provider::compilation
