// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "Program.hpp"

#include <hipdnn_plugin_sdk/PluginCache.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @file CodeObjectCache.hpp
/// @brief HIP MLOps JIT code objects through the backend cache (RFC 0026 §13 step 3).
///
/// A program compiled with hiprtc is looked up in the backend cache's `code` namespace before
/// it is compiled, and stored there after. The key names everything the compiler reads that the
/// backend does not: the target, the options, the program and the text of its source and of
/// every embedded header. The backend adds the compiler fingerprint and this plugin's version
/// and build ID itself.
namespace hip_kernel_provider::compilation
{

/// Namespace suffix of code objects: the backend's write-once code namespace.
inline constexpr std::string_view K_CODE_OBJECT_SUFFIX = "code";
/// Version of the key and value format under K_CODE_OBJECT_SUFFIX.
inline constexpr uint32_t K_CODE_OBJECT_SCHEMA = 1U;
/// Tag starting every code object key.
inline constexpr std::string_view K_CODE_OBJECT_KEY_TAG = "hkp.hip_mlops.code.v1";

/// Counts of the code object cache's outcomes in this plugin, for tests and diagnostics.
struct CodeObjectCacheCounters
{
    std::atomic<uint64_t> hits{0}; ///< Programs loaded from a cached code object.
    std::atomic<uint64_t> misses{0}; ///< Lookups that found no usable entry.
    std::atomic<uint64_t> compiles{0}; ///< Compilations started after a lookup.
    std::atomic<uint64_t> loadFailures{0}; ///< Cached code objects that failed to load.
};

/// The counters of this plugin.
CodeObjectCacheCounters& codeObjectCacheCounters();

/// The target ID hiprtc compiles for: the value of the first `--offload-arch=` option, or
/// nullopt if there is none. Every option is in the key too, so a later one is still covered.
std::optional<std::string_view> offloadTarget(const std::vector<std::string>& options);
/// True when @p options or the hipRTC/comgr append environment variables enable debug symbols,
/// relocatable device code, or LLVM temp-saving (`-g*`, `--gpu-debug`, `-fdebug-info-for-profiling`,
/// `--gpu-rdc`, `-fgpu-rdc`, `-save-temps*`), keeping the compile in process memory only
/// (RFC 0026 §7.1, §10.1).
bool embedsPerCompilePath(const std::vector<std::string>& options);

/// The cache key of the code object compiled from @p sources as @p programName for
/// @p targetId with @p options, in that order.
std::vector<uint8_t> codeObjectKey(std::string_view targetId,
                                   const std::vector<std::string>& options,
                                   std::string_view programName,
                                   const ProgramSources& sources);

/**
 * @brief Loads a program through the backend cache.
 *
 * Without cache callbacks, or when @p makeKey returns nullopt, this is `load(compile())` and
 * touches neither the cache nor the counters. Otherwise a hit loads the cached code object; a
 * miss or negative entry compiles, loads, and stores with HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT,
 * while a cached code object that fails to load compiles, loads, and repairs the entry with
 * HIPDNN_PLUGIN_CACHE_FLAG_REPLACE. A failed compile or load throws and stores nothing.
 *
 * Compiling and loading are parameters so tests can run this without a GPU.
 *
 * @param programName Names the program in log messages.
 * @param makeKey `std::optional<std::vector<uint8_t>>()`: the key, or nullopt to bypass the
 *        cache. Called only when callbacks are installed.
 * @param compile `std::vector<char>()`: compiles the code object; throws on failure.
 * @param load `std::shared_ptr<ProgramT>(std::vector<char>)`: loads a code object; throws
 *        HipdnnPluginException on failure. `ProgramT::binary()` returns the loaded bytes.
 */
template <typename ProgramT, typename MakeKey, typename Compile, typename Load>
std::shared_ptr<ProgramT> loadThroughCodeObjectCache(const std::string& programName,
                                                     const MakeKey& makeKey,
                                                     const Compile& compile,
                                                     const Load& load)
{
    namespace pc = hipdnn_plugin_sdk::plugin_cache;

    if(!pc::available())
    {
        return load(compile());
    }
    const std::optional<std::vector<uint8_t>> key = makeKey();
    if(!key.has_value())
    {
        return load(compile());
    }

    auto& counters = codeObjectCacheCounters();
    std::optional<std::vector<char>> cached;
    if(const auto entry = pc::get(K_CODE_OBJECT_SUFFIX, K_CODE_OBJECT_SCHEMA, *key);
       entry.has_value() && !entry->negative())
    {
        const auto bytes = entry->bytes();
        // The loaded program keeps its code object, so the bytes are copied out of the entry.
        cached.emplace(reinterpret_cast<const char*>(bytes.data),
                       reinterpret_cast<const char*>(bytes.data) + bytes.size);
    }

    bool loadFailed = false;
    if(cached.has_value())
    {
        counters.hits.fetch_add(1, std::memory_order_relaxed);
        HIPDNN_PLUGIN_LOG_INFO("Code object cache hit for " << programName);
        try
        {
            return load(std::move(*cached));
        }
        catch(const DeviceBindException&)
        {
            throw;
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            // The in-process module cache in front of this keeps a loaded program, so this
            // fires at most once per program and process.
            loadFailed = true;
            counters.loadFailures.fetch_add(1, std::memory_order_relaxed);
            HIPDNN_PLUGIN_LOG_WARN("Cached code object for "
                                   << programName << " failed to load, compiling: " << e.what());
        }
    }
    else
    {
        counters.misses.fetch_add(1, std::memory_order_relaxed);
        HIPDNN_PLUGIN_LOG_INFO("Code object cache miss for " << programName);
    }

    counters.compiles.fetch_add(1, std::memory_order_relaxed);
    auto program = load(compile());
    const std::vector<char>& binary = program->binary();
    pc::put(K_CODE_OBJECT_SUFFIX,
            K_CODE_OBJECT_SCHEMA,
            *key,
            pc::ConstBytes(reinterpret_cast<const uint8_t*>(binary.data()), binary.size()),
            loadFailed ? HIPDNN_PLUGIN_CACHE_FLAG_REPLACE : HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT);
    return program;
}

/// Compiles and loads @p programName with @p options on @p deviceOrdinal through the backend
/// cache. Throws HipdnnPluginException if the program is unknown or fails to compile or load.
std::shared_ptr<Program> loadProgram(const std::string& programName,
                                     const std::vector<std::string>& options,
                                     int deviceOrdinal);

/// Compiles and loads @p programName with @p options on the current HIP device through the
/// backend cache.
std::shared_ptr<Program> loadProgram(const std::string& programName,
                                     const std::vector<std::string>& options);

} // namespace hip_kernel_provider::compilation
