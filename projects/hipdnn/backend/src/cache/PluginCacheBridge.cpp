// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/PluginCacheBridge.hpp"

#include "cache/CodeIdentity.hpp"
#include "logging/Logging.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_NEGATIVE;
using hipdnn_data_sdk::utilities::cache::CacheKeyBuilder;
using hipdnn_data_sdk::utilities::cache::ConstBytes;

/// What a hit hands the plugin as its release_context: a reference that keeps the L0 bytes the
/// plugin reads alive until release.
using SharedValue = std::shared_ptr<const std::vector<uint8_t>>;

constexpr uint32_t KNOWN_PUT_FLAGS = HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE
                                     | HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT
                                     | HIPDNN_PLUGIN_CACHE_FLAG_REPLACE;

bool isSuffixComponentChar(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

void clearValue(hipdnnPluginCacheValue_t* out)
{
    if(out != nullptr)
    {
        out->data = nullptr;
        out->size = 0;
        out->release_context = nullptr;
    }
}

/// A put the cache kept in some tier, or found already kept, is a HIT; one it skipped or failed
/// is a dropped write, reported as a MISS.
hipdnnPluginCacheStatus_t statusOf(CacheWrite written)
{
    switch(written)
    {
    case CacheWrite::STORED:
    case CacheWrite::KEPT_EXISTING:
    case CacheWrite::MEMORY_ONLY:
        return HIPDNN_PLUGIN_CACHE_HIT;
    case CacheWrite::SKIPPED:
    case CacheWrite::FAILED:
    default:
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
}

} // namespace

std::string sanitizePluginCacheName(std::string_view pluginName)
{
    std::string sanitized;
    sanitized.reserve(pluginName.size());
    for(const char c : pluginName)
    {
        if(c >= 'A' && c <= 'Z')
        {
            sanitized.push_back(static_cast<char>(c - 'A' + 'a'));
        }
        else if((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')
        {
            sanitized.push_back(c);
        }
        else
        {
            sanitized.push_back('_');
        }
    }
    if(sanitized.empty())
    {
        sanitized.push_back('_');
    }
    return sanitized;
}

bool isValidPluginCacheSuffix(std::string_view suffix)
{
    if(suffix.empty() || suffix.front() == '/' || suffix.back() == '/')
    {
        return false;
    }
    char previous = '\0';
    for(const char c : suffix)
    {
        if(!isSuffixComponentChar(c) && (c != '/' || previous == '/'))
        {
            return false;
        }
        previous = c;
    }
    return true;
}

PluginCacheContext::PluginCacheContext(UnifiedCache& cache,
                                       std::string_view pluginName,
                                       std::string pluginVersion,
                                       PluginCodeIdentitySources identity,
                                       std::function<bool()> shuttingDown)
    : _cache(cache)
    , _name(sanitizePluginCacheName(pluginName))
    , _version(std::move(pluginVersion))
    , _identitySources(std::move(identity))
    , _shuttingDown(std::move(shuttingDown))
{
    _scopeEpochs.push_back(0);
    _activeScope.store(&_scopeEpochs.back(), std::memory_order_relaxed);
    _callbacks.struct_size = sizeof(hipdnnPluginCacheCallbacks_t);
    _callbacks.version = HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION;
    _callbacks.user_data = this;
    _callbacks.process_scope = &_scopeEpochs.back();
    _callbacks.get = &PluginCacheContext::getCallback;
    _callbacks.release = &PluginCacheContext::releaseCallback;
    _callbacks.put = &PluginCacheContext::putCallback;
}

std::shared_ptr<PluginCacheContext> PluginCacheContext::create(std::string_view pluginName,
                                                               std::string pluginVersion,
                                                               const std::filesystem::path& library,
                                                               std::function<bool()> shuttingDown)
{
    // Intentionally leaked, like UnifiedCache::instance(): a plugin may call its table from a
    // static destructor at exit, or after a dlclose that did not unmap it, so no context handed
    // to a plugin is ever freed. Dead ones only miss and drop. A reload of the same plugin build
    // revives its context, so plugins that are loaded and unloaded repeatedly do not grow it.
    static auto* s_mutex = new std::mutex();
    static auto* s_contexts
        = new std::unordered_map<std::string, std::vector<std::shared_ptr<PluginCacheContext>>>();

    std::string registryKey(pluginName);
    registryKey.push_back('\0');
    registryKey.append(pluginVersion);
    registryKey.push_back('\0');
    registryKey.append(library.u8string());
    registryKey.push_back('\0');
    if(!library.empty())
    {
        if(const auto stamp = stampOf(library))
        {
            registryKey.append(std::to_string(stamp->device)).push_back(':');
            registryKey.append(std::to_string(stamp->inode)).push_back(':');
            registryKey.append(std::to_string(stamp->size)).push_back(':');
            registryKey.append(std::to_string(stamp->modifiedNanoseconds));
        }
        else
        {
            registryKey.append("unreadable");
        }
    }
    else
    {
        registryKey.append("nolibrary");
    }
    const std::lock_guard<std::mutex> lock(*s_mutex);
    auto& pool = (*s_contexts)[registryKey];
    for(const auto& slot : pool)
    {
        // Reuse a slot only when it is dead AND no external owner still retains its shared_ptr,
        // rotating its scope token so any unloaded copy holding a by-value callback table misses.
        if(!slot->alive() && slot.use_count() == 1)
        {
            slot->reviveWithFreshScope();
            return slot;
        }
    }

    PluginCodeIdentitySources identity;
    identity.compilerFingerprint = [] { return compilerFingerprint(); };
    identity.libraryBuildId = [library]() -> std::optional<std::string> {
        if(library.empty())
        {
            return std::nullopt;
        }
        return libraryRevisionFallback(UnifiedCache::instance(), library);
    };
    auto context = std::make_shared<PluginCacheContext>(UnifiedCache::instance(),
                                                        pluginName,
                                                        std::move(pluginVersion),
                                                        std::move(identity),
                                                        std::move(shuttingDown));
    pool.push_back(context);
    return context;
}

std::string PluginCacheContext::nameSpaceFor(std::string_view suffix) const
{
    std::string nameSpace = "plugins/";
    nameSpace.append(_name);
    nameSpace.push_back('/');
    nameSpace.append(suffix);
    return nameSpace;
}

void PluginCacheContext::markDead()
{
    _alive.store(false, std::memory_order_release);
}

void PluginCacheContext::reviveWithFreshScope()
{
    {
        const std::lock_guard<std::mutex> lock(_scopeMutex);
        _scopeEpochs.push_back(0);
        auto* nextScope = &_scopeEpochs.back();
        _callbacks.process_scope = nextScope;
        _activeScope.store(nextScope, std::memory_order_release);
    }
    _alive.store(true, std::memory_order_release);
}

bool PluginCacheContext::isRetiredScope(const void* scope)
{
    const std::lock_guard<std::mutex> lock(_scopeMutex);
    for(const auto& token : _scopeEpochs)
    {
        if(&token == scope)
        {
            return true;
        }
    }
    return false;
}

bool PluginCacheContext::usable() const
{
    return alive() && !(_shuttingDown && _shuttingDown());
}

void PluginCacheContext::logBadArgumentsOnce(const char* what)
{
    if(!_loggedBadArguments.exchange(true))
    {
        HIPDNN_BACKEND_LOG_WARN("Plugin '{}' called the cache with {}; the call returns "
                                "HIPDNN_PLUGIN_CACHE_ERROR. Later bad calls are not logged.",
                                _name,
                                what);
    }
}

std::optional<NamespaceSpec> PluginCacheContext::specFor(
    void* scope, const char* nsSuffix, uint32_t schema, const void* key, size_t keySize)
{
    if(scope != _activeScope.load(std::memory_order_acquire))
    {
        logBadArgumentsOnce("an unknown scope");
        return std::nullopt;
    }
    if(nsSuffix == nullptr || !isValidPluginCacheSuffix(nsSuffix))
    {
        logBadArgumentsOnce("an invalid namespace suffix");
        return std::nullopt;
    }
    if(key == nullptr && keySize != 0)
    {
        logBadArgumentsOnce("a null key");
        return std::nullopt;
    }

    const std::string_view suffix(nsSuffix);
    NamespaceSpec spec;
    spec.name = nameSpaceFor(suffix);
    spec.schemaVersion = schema;
    if(suffix == CODE_SUFFIX)
    {
        spec.code = true;
        spec.replaceable = false;
    }
    else
    {
        spec.replaceable = true;
    }
    return spec;
}

std::optional<PluginCacheContext::CodeIdentity> PluginCacheContext::codeIdentity()
{
    const std::lock_guard<std::mutex> lock(_identityMutex);
    if(_identity.has_value())
    {
        return _identity;
    }
    try
    {
        const auto fingerprint = _identitySources.compilerFingerprint
                                     ? _identitySources.compilerFingerprint()
                                     : std::nullopt;
        auto buildId
            = _identitySources.libraryBuildId ? _identitySources.libraryBuildId() : std::nullopt;
        if(fingerprint && buildId)
        {
            _identity = CodeIdentity{*fingerprint, std::move(*buildId)};
            return _identity;
        }
        if(!_loggedMissingIdentity.exchange(true))
        {
            HIPDNN_BACKEND_LOG_WARN(
                "Plugin '{}': the {} cannot be computed, so its code cache namespace runs in "
                "process memory (L0) only until available.",
                _name,
                fingerprint ? "plugin library build ID" : "compiler fingerprint");
        }
    }
    catch(...)
    {
        if(!_loggedMissingIdentity.exchange(true))
        {
            HIPDNN_BACKEND_LOG_WARN("Plugin '{}': computing the code cache identity failed, so "
                                    "its code cache namespace runs in process memory (L0) only.",
                                    _name);
        }
    }
    return std::nullopt;
}

std::vector<uint8_t>
    PluginCacheContext::cacheKeyFor(NamespaceSpec& spec, const void* key, size_t keySize)
{
    const ConstBytes pluginKey(static_cast<const uint8_t*>(key), keySize);
    if(!spec.code)
    {
        return {pluginKey.data, pluginKey.data + pluginKey.size};
    }
    const auto identity = codeIdentity();
    if(!identity)
    {
        spec.memoryOnly = true;
        return CacheKeyBuilder(CODE_KEY_TAG)
            .addString("memory-only:" + std::to_string(reinterpret_cast<uintptr_t>(this)))
            .addString(_version)
            .addBytes(pluginKey)
            .take();
    }
    return CacheKeyBuilder(CODE_KEY_TAG)
        .addDigest(identity->fingerprint)
        .addString(_version)
        .addString(identity->buildId)
        .addBytes(pluginKey)
        .take();
}

hipdnnPluginCacheStatus_t PluginCacheContext::get(void* scope,
                                                  const char* nsSuffix,
                                                  uint32_t schema,
                                                  const void* key,
                                                  size_t keySize,
                                                  hipdnnPluginCacheValue_t* out)
{
    clearValue(out);
    if(out == nullptr)
    {
        logBadArgumentsOnce("a null output value");
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if(scope != _activeScope.load(std::memory_order_acquire) && isRetiredScope(scope))
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
    auto spec = specFor(scope, nsSuffix, schema, key, keySize);
    if(!spec)
    {
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if(!usable())
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
    const auto cacheKey = cacheKeyFor(*spec, key, keySize);

    const auto found = _cache.get(*spec, cacheKey);
    if(!found || !found->bytes)
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }

    // Zero copy: the plugin reads the L0 bytes, kept alive by a reference it releases.
    auto holder = std::make_unique<SharedValue>(found->bytes);
    out->data = (*holder)->data();
    out->size = (*holder)->size();
    out->release_context = holder.release();
    return (found->flags & CACHE_ENTRY_NEGATIVE) != 0 ? HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE
                                                      : HIPDNN_PLUGIN_CACHE_HIT;
}

hipdnnPluginCacheStatus_t PluginCacheContext::put(void* scope,
                                                  const char* nsSuffix,
                                                  uint32_t schema,
                                                  const void* key,
                                                  size_t keySize,
                                                  const void* value,
                                                  size_t valueSize,
                                                  uint32_t flags)
{
    if(scope != _activeScope.load(std::memory_order_acquire) && isRetiredScope(scope))
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
    auto spec = specFor(scope, nsSuffix, schema, key, keySize);
    if(!spec)
    {
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if(value == nullptr && valueSize != 0)
    {
        logBadArgumentsOnce("a null value");
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if((flags & ~KNOWN_PUT_FLAGS) != 0)
    {
        logBadArgumentsOnce("unknown put flags");
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if((flags & HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT) != 0
       && (flags & HIPDNN_PLUGIN_CACHE_FLAG_REPLACE) != 0)
    {
        logBadArgumentsOnce("mutually exclusive put flags");
        return HIPDNN_PLUGIN_CACHE_ERROR;
    }
    if(!usable())
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
    const auto cacheKey = cacheKeyFor(*spec, key, keySize);

    const ConstBytes bytes(static_cast<const uint8_t*>(value), valueSize);
    const auto extraFlags = (flags & HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE) != 0
                                ? static_cast<uint16_t>(CACHE_ENTRY_NEGATIVE)
                                : uint16_t{0};
    std::optional<PutMode> modeOverride;
    if((flags & HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT) != 0)
    {
        modeOverride = PutMode::IF_ABSENT;
    }
    else if((flags & HIPDNN_PLUGIN_CACHE_FLAG_REPLACE) != 0)
    {
        modeOverride = PutMode::REPLACE;
    }
    return statusOf(_cache.put(*spec, cacheKey, bytes, extraFlags, modeOverride));
}

hipdnnPluginCacheStatus_t PluginCacheContext::getCallback(void* userData,
                                                          void* scope,
                                                          const char* nsSuffix,
                                                          uint32_t schema,
                                                          const void* key,
                                                          size_t keySize,
                                                          hipdnnPluginCacheValue_t* out)
{
    try
    {
        if(userData == nullptr)
        {
            clearValue(out);
            return HIPDNN_PLUGIN_CACHE_ERROR;
        }
        return static_cast<PluginCacheContext*>(userData)->get(
            scope, nsSuffix, schema, key, keySize, out);
    }
    catch(...)
    {
        clearValue(out);
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
}

void PluginCacheContext::releaseCallback([[maybe_unused]] void* userData, void* releaseContext)
{
    // Never touches the context: a value may be released after its plugin's context is dead.
    const std::unique_ptr<SharedValue> holder(static_cast<SharedValue*>(releaseContext));
}

hipdnnPluginCacheStatus_t PluginCacheContext::putCallback(void* userData,
                                                          void* scope,
                                                          const char* nsSuffix,
                                                          uint32_t schema,
                                                          const void* key,
                                                          size_t keySize,
                                                          const void* value,
                                                          size_t valueSize,
                                                          uint32_t flags)
{
    try
    {
        if(userData == nullptr)
        {
            return HIPDNN_PLUGIN_CACHE_ERROR;
        }
        return static_cast<PluginCacheContext*>(userData)->put(
            scope, nsSuffix, schema, key, keySize, value, valueSize, flags);
    }
    catch(...)
    {
        return HIPDNN_PLUGIN_CACHE_MISS;
    }
}

} // namespace hipdnn_backend::cache
