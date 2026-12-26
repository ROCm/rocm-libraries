// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "HipdnnBackendPluginLoadingMode.h"
#include "cache/BackoffCacheStore.hpp"
#include "cache/CacheStore.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <hipdnn_data_sdk/logging/CallbackTypes.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

/// @file CacheStorePluginManager.hpp
/// @brief Discovery, registration, and C-to-ICacheStore adaptation for cache-store plugins
/// (RFC 0026 §8.3, R17).
namespace hipdnn_backend::cache
{

/// Extracts the lowercase URL scheme before `://`, or empty if @p url has no valid scheme.
std::string parseStoreScheme(std::string_view url);

/// Resolves the search paths for cache-store plugins: `HIPDNN_CACHE_PLUGIN_DIR` (`;`-separated,
/// read via `getSecureEnv` so secure execution ignores it) when set, otherwise the default
/// `hipdnn_plugins/cache/` directory beside the backend module.
std::vector<std::filesystem::path> resolveCacheStorePluginPaths();

/// Metadata describing one available cache backend (built-in `"file"` or a loaded plugin).
struct CacheBackendDescriptor
{
    std::string schemes; ///< `;`-separated lowercase schemes.
    std::string pluginName;
    std::string pluginVersion;
    std::string apiVersion;
    bool isBuiltIn = false;
};

class CacheStorePluginManager
{
public:
    using ExitCheck = std::function<bool()>;
    using BackoffFactory = std::function<BackoffOptions()>;

    /// Process-wide singleton that resolves paths from the environment (`HIPDNN_CACHE_PLUGIN_DIR`
    /// or `hipdnn_plugins/cache/`) and keeps loaded plugin libraries alive for the process.
    static CacheStorePluginManager& defaultInstance();
    /// Propagates global log-level updates to all loaded cache-store plugins.
    static void setPluginLogLevel(hipdnnSeverity_t level);

    /// Constructs an isolated manager over @p searchPaths, for unit tests. Loaded `SharedLibrary`
    /// handles remain process-lifetime in an internal pool so plugins are never unloaded early.
    explicit CacheStorePluginManager(std::vector<std::filesystem::path> searchPaths,
                                     ExitCheck exitCheck = {},
                                     BackoffFactory backoffFactory = {},
                                     bool dynamicEnvPaths = false);

    /// Updates programmatic plugin search paths (`ADDITIVE` or `ABSOLUTE`). Throws
    /// `HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED)` when @p hasActiveHandles is true and the
    /// resulting configuration differs from the current one.
    void setPluginPaths(const std::vector<std::filesystem::path>& pluginPaths,
                        hipdnnPluginLoadingMode_ext_t loadingMode,
                        bool hasActiveHandles);

    /// Monotonic counter incremented whenever programmatic plugin paths change.
    uint64_t pathConfigRevision() const noexcept;

    /// Two-call query/fill of loaded cache-store plugin file paths.
    void getLoadedPluginFiles(size_t* numPlugins, char** pluginPaths, size_t* maxStringLen);

    /// Returns the built-in `"file"` backend followed by all loaded cache-store plugins in the
    /// active search path set.
    std::vector<CacheBackendDescriptor> getBackendInfos();

    /// True if any plugin in the configured paths serves the scheme of @p url.
    bool hasSchemeForUrl(std::string_view url);

    /// Opens a store for @p url via the plugin registered for its scheme, wrapped in the C6
    /// `READ_ONLY` latch, process-exit guard, and C9 `BackoffCacheStore`. Returns nullptr if no
    /// plugin serves the scheme or opening fails.
    std::unique_ptr<ICacheStore> open(const std::string& url, bool writable);

private:
    struct SchemeEntry
    {
        std::string pluginName;
        const void* libraryToken = nullptr;
    };

    struct PathSetRegistry
    {
        std::map<std::string, SchemeEntry> schemes;
        std::set<std::filesystem::path> loadedFiles;
    };

    /// Published registries are immutable and never erased, even when the active paths change.
    const PathSetRegistry& ensureLoaded();
    std::vector<std::filesystem::path> effectiveSearchPaths();

    const bool _dynamicEnvPaths = false;
    std::vector<std::filesystem::path> _fixedPaths;
    hipdnnPluginLoadingMode_ext_t _loadingMode = HIPDNN_PLUGIN_LOADING_ADDITIVE;
    std::set<std::filesystem::path> _customPaths;
    std::atomic<uint64_t> _pathConfigRevision{0};
    ExitCheck _exitCheck;
    BackoffFactory _backoffFactory;
    std::mutex _mutex;
    std::map<std::vector<std::filesystem::path>, PathSetRegistry> _registries;
};

} // namespace hipdnn_backend::cache
