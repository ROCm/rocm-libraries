// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CodeObjectCache.hpp"
#include "device/ScopedDevice.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>
#include <hipdnn_data_sdk/utilities/cache/CompilerEnvironment.hpp>

#include <algorithm>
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

using hipdnn_data_sdk::utilities::cache::CacheKeyBuilder;
using hipdnn_data_sdk::utilities::cache::compilerEnvironment;
using hipdnn_data_sdk::utilities::cache::isCacheableCompilerOption;

// Include the environment in the provider's own key too: an older backend may have frozen
// its compiler fingerprint, and standalone binary/module lookups never reach the backend.
bool addCompileInputs(CacheKeyBuilder& builder, const std::vector<std::string>& options)
{
    const auto environment = compilerEnvironment();
    if(!environment.cacheable
       || !std::all_of(options.begin(), options.end(), isCacheableCompilerOption))
    {
        return false;
    }
    builder.addUnsigned(options.size());
    for(const auto& option : options)
    {
        builder.addString(option);
    }
    if(!environment.entries.empty())
    {
        // A persistent cache stores its key verbatim. Don't copy environment values there.
        CacheKeyBuilder settings("hkp.hiprtc.environment.v1");
        for(const auto& entry : environment.entries)
        {
            settings.addString(entry);
        }
        const auto& bytes = settings.bytes();
        builder.addDigest(hipdnn_data_sdk::utilities::sha256(bytes.data(), bytes.size()));
    }
    else
    {
        builder.addString("");
    }
    return true;
}

} // namespace

std::optional<std::string> hiprtcBinaryKey(std::string_view programName,
                                           const std::vector<std::string>& options)
{
    CacheKeyBuilder builder("hkp.hiprtc.binary.v1");
    if(!addCompileInputs(builder, options))
    {
        return std::nullopt;
    }
    const auto& bytes = builder.addString(programName).bytes();
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::optional<std::vector<uint8_t>> codeObjectKey(std::string_view targetId,
                                                  const std::vector<std::string>& options,
                                                  std::string_view programName,
                                                  const ProgramSources& sources)
{
    using hipdnn_data_sdk::utilities::sha256;

    CacheKeyBuilder builder(K_CODE_OBJECT_KEY_TAG);
    builder.addString(targetId);
    if(!addCompileInputs(builder, options))
    {
        return std::nullopt;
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
