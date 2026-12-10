// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CodeObjectCache.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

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
                                     const std::vector<std::string>& options)
{
    const auto sources = loadProgramSources(programName);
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
        [&] { return Program::compile(programName, sources, options); },
        [&](std::vector<char> codeObject) {
            return std::make_shared<Program>(
                Program::LoadCodeObject{}, programName, std::move(codeObject));
        });
}

} // namespace hip_kernel_provider::compilation
