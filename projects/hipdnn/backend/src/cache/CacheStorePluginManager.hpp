// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/BackoffCacheStore.hpp"
#include "cache/CacheStore.hpp"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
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

class CacheStorePluginManager
{
public:
    using ExitCheck = std::function<bool()>;
    using BackoffFactory = std::function<BackoffOptions()>;

    /// Process-wide singleton that resolves paths from the environment (`HIPDNN_CACHE_PLUGIN_DIR`
    /// or `hipdnn_plugins/cache/`) and keeps loaded plugin libraries alive for the process.
    static CacheStorePluginManager& defaultInstance();

    /// Constructs an isolated manager over @p searchPaths, for unit tests. Loaded `SharedLibrary`
    /// handles remain process-lifetime in an internal pool so plugins are never unloaded early.
    explicit CacheStorePluginManager(std::vector<std::filesystem::path> searchPaths,
                                     ExitCheck exitCheck = {},
                                     BackoffFactory backoffFactory = {});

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
    };

    PathSetRegistry& ensureLoaded(const std::vector<std::filesystem::path>& paths);

    bool _dynamicEnvPaths = false;
    std::vector<std::filesystem::path> _fixedPaths;
    ExitCheck _exitCheck;
    BackoffFactory _backoffFactory;
    std::mutex _mutex;
    std::map<std::vector<std::filesystem::path>, PathSetRegistry> _registries;
};

} // namespace hipdnn_backend::cache
