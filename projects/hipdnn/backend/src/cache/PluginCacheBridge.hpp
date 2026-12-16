// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>

#include <atomic>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

/// @file PluginCacheBridge.hpp
/// @brief The plugin cache callback set (RFC 0026 §11.3): one context per loaded engine plugin,
/// whose C table routes the plugin's get/put calls into the unified cache.
///
/// Entries live under `plugins/<sanitized plugin name>/<suffix>`. The suffix `code` is a code
/// namespace (write-once, memory-only under secure execution) whose keys the backend prefixes
/// with the compiler fingerprint, the plugin version and the plugin library's build ID; every
/// other suffix is a replaceable record namespace. Nothing here throws across the C boundary.
namespace hipdnn_backend::cache
{

/// Where a context gets the parts of a code key that the plugin does not supply. Each is called
/// at most once, the first time the plugin uses its code namespace.
struct PluginCodeIdentitySources
{
    std::function<std::optional<hipdnn_data_sdk::utilities::Sha256Digest>()> compilerFingerprint;
    std::function<std::optional<std::string>()> libraryBuildId;
};

/// The name a plugin's namespaces are filed under: lower-case ASCII letters and digits kept,
/// upper-case letters lowered, everything else mapped to '_'. An empty name becomes "_".
std::string sanitizePluginCacheName(std::string_view pluginName);

/// True for a namespace suffix a plugin may use: components of [a-z0-9_-] separated by single
/// '/', with no leading or trailing '/'. A '.' is never valid, so neither is "..".
bool isValidPluginCacheSuffix(std::string_view suffix);

/// One plugin's view of the cache, and the callback table handed to it.
///
/// The table points at this object, so the object must stay alive, at a fixed address, for as
/// long as the plugin may call it. Contexts from create() are never freed. After markDead() or
/// once process exit has begun, every get is a miss and every put is dropped.
class PluginCacheContext
{
public:
    /// The code-namespace suffix.
    static constexpr std::string_view CODE_SUFFIX = "code";
    /// The tag that versions how a code key wraps the plugin's key.
    static constexpr std::string_view CODE_KEY_TAG = "hipdnn.plugin_code.v1";

    /// A context over @p cache, for tests and for create().
    /// @param pluginName The plugin's reported name; sanitized here.
    /// @param pluginVersion The plugin's reported version string, part of every code key.
    /// @param identity Providers of the compiler fingerprint and the library build ID.
    /// @param shuttingDown True once process exit has begun.
    PluginCacheContext(UnifiedCache& cache,
                       std::string_view pluginName,
                       std::string pluginVersion,
                       PluginCodeIdentitySources identity,
                       std::function<bool()> shuttingDown);

    /// A context over the process-wide cache for the plugin loaded from @p library: the
    /// compiler fingerprint is compilerFingerprint() and the build ID is
    /// libraryRevisionFallback() of @p library. Contexts are kept in a process-lifetime registry
    /// that is intentionally leaked, so a table never dangles, even when a plugin calls it from a
    /// static destructor at exit or after a dlclose that did not unmap it. Loading the same
    /// plugin (name, version and library path) again returns its existing context, made alive
    /// again, so repeated reloads do not grow the registry.
    static std::shared_ptr<PluginCacheContext> create(std::string_view pluginName,
                                                      std::string pluginVersion,
                                                      const std::filesystem::path& library,
                                                      std::function<bool()> shuttingDown);

    PluginCacheContext(const PluginCacheContext&) = delete;
    PluginCacheContext& operator=(const PluginCacheContext&) = delete;
    PluginCacheContext(PluginCacheContext&&) = delete;
    PluginCacheContext& operator=(PluginCacheContext&&) = delete;
    ~PluginCacheContext() = default;

    /// The table to hand to the plugin. Its user_data and process_scope are this object.
    const hipdnnPluginCacheCallbacks_t& callbacks() const
    {
        return _callbacks;
    }

    /// The sanitized plugin name.
    const std::string& pluginName() const
    {
        return _name;
    }

    /// "plugins/<sanitized plugin name>/<suffix>".
    std::string nameSpaceFor(std::string_view suffix) const;

    /// Turns every later get into a miss and every later put into a dropped write. The table
    /// stays callable.
    void markDead();
    /// Revives an unreferenced dead slot with a fresh scope epoch, for create().
    void reviveWithFreshScope();

    bool alive() const
    {
        return _alive.load(std::memory_order_acquire);
    }

private:
    struct CodeIdentity
    {
        hipdnn_data_sdk::utilities::Sha256Digest fingerprint{};
        std::string buildId;
    };

    static hipdnnPluginCacheStatus_t getCallback(void* userData,
                                                 void* scope,
                                                 const char* nsSuffix,
                                                 uint32_t schema,
                                                 const void* key,
                                                 size_t keySize,
                                                 hipdnnPluginCacheValue_t* out);
    static void releaseCallback(void* userData, void* releaseContext);
    static hipdnnPluginCacheStatus_t putCallback(void* userData,
                                                 void* scope,
                                                 const char* nsSuffix,
                                                 uint32_t schema,
                                                 const void* key,
                                                 size_t keySize,
                                                 const void* value,
                                                 size_t valueSize,
                                                 uint32_t flags);

    hipdnnPluginCacheStatus_t get(void* scope,
                                  const char* nsSuffix,
                                  uint32_t schema,
                                  const void* key,
                                  size_t keySize,
                                  hipdnnPluginCacheValue_t* out);
    hipdnnPluginCacheStatus_t put(void* scope,
                                  const char* nsSuffix,
                                  uint32_t schema,
                                  const void* key,
                                  size_t keySize,
                                  const void* value,
                                  size_t valueSize,
                                  uint32_t flags);

    /// False once dead or once process exit has begun.
    bool usable() const;
    /// The spec for @p nsSuffix, or nothing (logged once) if the arguments are invalid.
    std::optional<NamespaceSpec> specFor(
        void* scope, const char* nsSuffix, uint32_t schema, const void* key, size_t keySize);
    /// The key the cache sees: the plugin's key for records, the wrapped key for code (falling
    /// back to a memory-only per-context key when the code identity cannot be computed, §7.1).
    std::vector<uint8_t> cacheKeyFor(NamespaceSpec& spec, const void* key, size_t keySize);
    std::optional<CodeIdentity> codeIdentity();
    bool isRetiredScope(const void* scope);
    void logBadArgumentsOnce(const char* what);

    UnifiedCache& _cache;
    std::string _name;
    std::string _version;
    PluginCodeIdentitySources _identitySources;
    std::function<bool()> _shuttingDown;
    std::atomic<bool> _alive{true};
    std::atomic<const void*> _activeScope{nullptr};

    std::mutex _scopeMutex;
    std::deque<uint8_t> _scopeEpochs;

    std::mutex _identityMutex;
    std::optional<CodeIdentity> _identity;
    std::atomic<bool> _loggedMissingIdentity{false};
    std::atomic<bool> _loggedBadArguments{false};

    hipdnnPluginCacheCallbacks_t _callbacks{};
};

} // namespace hipdnn_backend::cache
