// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <string>
#include <string_view>
#include <vector>

/// @file CompilerEnvironment.hpp
/// @brief HIPRTC code-generation inputs shared by provider and backend caches (RFC 0026 §7.1).
/// @since 0.3.0
namespace hipdnn_data_sdk::utilities::cache
{

/// Admit only self-contained options. In particular, a path (-include, --config, @response,
/// etc.) does not identify the contents of the file. Unknown, quoted and forwarded options,
/// debug info, relocatable code and saved temporaries all bypass reuse.
inline bool isCacheableCompilerOption(std::string_view option)
{
    constexpr std::string_view ARCH = "--offload-arch=";
    constexpr std::string_view WORD
        = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
    if(option.substr(0, ARCH.size()) == ARCH)
    {
        return option.size() > ARCH.size()
               && option.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_:+-", ARCH.size())
                      == std::string_view::npos;
    }
    if(option.substr(0, 2) == "-D")
    {
        // Include numeric initializers emitted by the HIP MLOps provider.
        option.remove_prefix(2);
        const auto equals = option.find('=');
        const auto name = option.substr(0, equals);
        return !name.empty() && name.find_first_not_of(WORD) == std::string_view::npos
               && (equals == std::string_view::npos
                   || option.find_first_not_of(
                          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-,{}:",
                          equals + 1)
                          == std::string_view::npos);
    }
    return option == "-std=c++17" || option == "-nostdinc" || option == "-nostdinc++"
           || option == "-O0" || option == "-O1" || option == "-O2" || option == "-O3"
           || option == "-ffast-math" || option == "-fno-fast-math" || option == "-g0"
           || option == "-gno-record-gcc-switches" || option == "-fno-gpu-rdc"
           || option == "-fno-debug-info-for-profiling";
}

/// A single snapshot for both the bypass decision and the key. Never cache this snapshot:
/// HIPRTC can read a different environment on the next compile.
struct CompilerEnvironment
{
    bool cacheable = true;
    std::vector<std::string> entries;
};

/// Nonempty code-generation variables in fixed order. Logging, timing and cache controls
/// do not change generated code. Callers must keep the environment stable during a compile.
inline CompilerEnvironment compilerEnvironment()
{
    CompilerEnvironment result;
    // These overrides select mutable external files or produce per-compile paths.
    for(const auto* name :
        {"HIP_DEVICE_LIB_PATH", "LLVM_PATH", "CLANG_CONFIG_PATH", "AMD_COMGR_SAVE_LLVM_TEMPS"})
    {
        if(!getSecureEnv(name).empty())
        {
            result.cacheable = false;
            return result;
        }
    }
    // COMGR driver options (comgr-env.cpp) and HIPRTC compile/link options (rocclr flags.hpp).
    for(const auto* name : {"AMD_COMGR_DRIVER_OPTIONS_APPEND",
                            "HIPRTC_COMPILE_OPTIONS_APPEND",
                            "HIPRTC_LINK_OPTIONS_APPEND"})
    {
        const auto value = getSecureEnv(name);
        if(value.empty())
        {
            continue;
        }
        constexpr std::string_view SPACE = " \t\n\r\f\v";
        const std::string_view options(value);
        auto start = options.find_first_not_of(SPACE);
        while(start != std::string_view::npos)
        {
            const auto end = options.find_first_of(SPACE, start);
            if(!isCacheableCompilerOption(options.substr(start, end - start)))
            {
                result.cacheable = false;
                return result;
            }
            start = options.find_first_not_of(SPACE, end);
        }
        result.entries.push_back(std::string(name) + "=" + value);
    }
    for(const auto* name :
        {"AMD_COMGR_USE_EMBEDDED_LIBCXX", "GPU_ENABLE_WGP_MODE", "CLANG_NO_DEFAULT_CONFIG"})
    {
        const auto value = getSecureEnv(name);
        if(!value.empty())
        {
            result.entries.push_back(std::string(name) + "=" + value);
        }
    }
    return result;
}

} // namespace hipdnn_data_sdk::utilities::cache
