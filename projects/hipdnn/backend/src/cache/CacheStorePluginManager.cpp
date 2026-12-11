// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheStorePluginManager.hpp"

#include "PlatformUtils.hpp"
#include "cache/CacheConfig.hpp"
#include "logging/Logging.hpp"
#include "plugin/SharedLibrary.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/CachePluginApi.h>
#include <hipdnn_plugin_sdk/PluginDataTypeHelpers.hpp>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <set>
#include <system_error>
#include <utility>

namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::getSecureEnv;
using hipdnn_data_sdk::utilities::toLower;
using hipdnn_data_sdk::utilities::trim;

std::atomic<bool> s_processExiting{false};

void registerProcessExitFlag()
{
    static const bool s_registered = [] {
        std::atexit([] { s_processExiting.store(true, std::memory_order_release); });
        return true;
    }();
    (void)s_registered;
}

bool defaultExitCheck()
{
    return s_processExiting.load(std::memory_order_acquire)
           || platform_utilities::isProcessTerminating();
}

BackoffOptions defaultBackoffOptions()
{
    BackoffOptions options;
    options.log
        = [](const std::string& message) { HIPDNN_BACKEND_LOG_WARN("unified cache: {}", message); };
    return options;
}

bool isValidScheme(std::string_view scheme)
{
    if(scheme.empty())
    {
        return false;
    }
    const char first = scheme.front();
    if(first < 'a' || first > 'z')
    {
        return false;
    }
    return std::all_of(scheme.begin() + 1, scheme.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.';
    });
}

std::vector<std::string> splitSchemes(std::string_view raw)
{
    std::vector<std::string> out;
    size_t start = 0;
    while(start <= raw.size())
    {
        const auto end = std::min(raw.find(';', start), raw.size());
        auto item = toLower(trim(std::string(raw.substr(start, end - start))));
        if(isValidScheme(item) && item != "file")
        {
            if(std::find(out.begin(), out.end(), item) == out.end())
            {
                out.push_back(std::move(item));
            }
        }
        start = end + 1;
    }
    return out;
}

/// Loaded plugin libraries stay mapped for the life of the process (RFC 0026 §8.3), so store
/// instances and leaked singletons never call into an unloaded code segment.
struct LoadedCachePlugin
{
    plugin::SharedLibrary library;
    std::string name;
    std::string version;
    std::vector<std::string> schemes;
    hipdnnPluginStatus_t (*getSchemes)(const char**) = nullptr;
    hipdnnPluginStatus_t (*openStore)(const char*, int, hipdnnCacheStoreTable_t*) = nullptr;
    void (*getLastError)(const char**) = nullptr;

    explicit LoadedCachePlugin(plugin::SharedLibrary&& lib)
        : library(std::move(lib))
    {
    }

    std::string lastError() const noexcept
    {
        if(getLastError == nullptr)
        {
            return {};
        }
        const char* message = nullptr;
        getLastError(&message);
        return message != nullptr ? std::string(message) : std::string{};
    }
};

class ImmortalPluginPool
{
public:
    static ImmortalPluginPool& instance()
    {
        static auto* s_pool = new ImmortalPluginPool();
        return *s_pool;
    }

    const LoadedCachePlugin* load(const std::filesystem::path& filePath)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        try
        {
            std::error_code ec;
            auto key = std::filesystem::weakly_canonical(filePath, ec);
            if(ec)
            {
                key = filePath;
            }
            if(const auto found = _byPath.find(key); found != _byPath.end())
            {
                return found->second.get();
            }

            plugin::SharedLibrary lib(filePath);
            const auto actualKey = lib.libraryPath();
            if(const auto found = _byPath.find(actualKey); found != _byPath.end())
            {
                return found->second.get();
            }

            auto* getName
                = lib.getSymbol<hipdnnPluginStatus_t (*)(const char**)>("hipdnnPluginGetName");
            auto* getVersion
                = lib.getSymbol<hipdnnPluginStatus_t (*)(const char**)>("hipdnnPluginGetVersion");
            auto* getType = lib.getSymbol<hipdnnPluginStatus_t (*)(hipdnnPluginType_t*)>(
                "hipdnnPluginGetType");
            auto* getLastError
                = lib.getSymbol<void (*)(const char**)>("hipdnnPluginGetLastErrorString");
            auto* setLogging = lib.getSymbol<hipdnnPluginStatus_t (*)(hipdnnCallback_t)>(
                "hipdnnPluginSetLoggingCallback");
            auto* getSchemes = lib.getSymbol<hipdnnPluginStatus_t (*)(const char**)>(
                "hipdnnCachePluginGetSchemes");
            auto* openStore = lib.getSymbol<hipdnnPluginStatus_t (*)(
                const char*, int, hipdnnCacheStoreTable_t*)>("hipdnnCachePluginOpen");

            hipdnnPluginStatus_t (*setLogLevel)(hipdnnSeverity_t) = nullptr;
            try
            {
                setLogLevel = lib.getSymbol<hipdnnPluginStatus_t (*)(hipdnnSeverity_t)>(
                    "hipdnnPluginSetLogLevel");
            }
            catch(...)
            {
                setLogLevel = nullptr;
            }

            hipdnnPluginType_t type = HIPDNN_PLUGIN_TYPE_UNSPECIFIED;
            if(getType(&type) != HIPDNN_PLUGIN_STATUS_SUCCESS || type != HIPDNN_PLUGIN_TYPE_CACHE)
            {
                HIPDNN_BACKEND_LOG_WARN("unified cache: skipping plugin '{}': expected "
                                        "HIPDNN_PLUGIN_TYPE_CACHE, got {}",
                                        filePath.string(),
                                        toString(type));
                return nullptr;
            }

            const char* rawName = nullptr;
            const char* rawVersion = nullptr;
            const char* rawSchemes = nullptr;
            if(getName(&rawName) != HIPDNN_PLUGIN_STATUS_SUCCESS || rawName == nullptr
               || getVersion(&rawVersion) != HIPDNN_PLUGIN_STATUS_SUCCESS || rawVersion == nullptr
               || getSchemes(&rawSchemes) != HIPDNN_PLUGIN_STATUS_SUCCESS || rawSchemes == nullptr)
            {
                HIPDNN_BACKEND_LOG_WARN(
                    "unified cache: cache-store plugin '{}' failed metadata or scheme query",
                    filePath.string());
                return nullptr;
            }

            (void)setLogging(logging::backendLoggingCallback);
            if(setLogLevel != nullptr)
            {
                hipdnnSeverity_t level{};
                logging::getGlobalLogLevel(level);
                (void)setLogLevel(level);
            }

            auto loaded = std::make_unique<LoadedCachePlugin>(std::move(lib));
            loaded->name = rawName;
            loaded->version = rawVersion;
            loaded->schemes = splitSchemes(rawSchemes);
            loaded->getSchemes = getSchemes;
            loaded->openStore = openStore;
            loaded->getLastError = getLastError;

            const auto* ptr = loaded.get();
            _byPath.emplace(actualKey, std::move(loaded));
            if(key != actualKey)
            {
                _byPath.emplace(key, nullptr);
                _byPath[key].reset();
                // Keep alias lookup consistent on canonical path only; actualKey is authoritative.
                _byPath.erase(key);
            }
            return ptr;
        }
        catch(const std::exception& e)
        {
            HIPDNN_BACKEND_LOG_WARN("unified cache: failed to load cache-store plugin '{}': {}",
                                    filePath.string(),
                                    e.what());
            return nullptr;
        }
    }

private:
    std::mutex _mutex;
    std::map<std::filesystem::path, std::unique_ptr<LoadedCachePlugin>> _byPath;
};

bool isSharedLibraryCandidate(const std::filesystem::path& path)
{
#if defined(_WIN32)
    return toLower(path.extension().string()) == ".dll";
#elif defined(__APPLE__)
    return path.extension() == ".dylib";
#else
    const auto name = path.filename().string();
    return path.extension() == ".so" || name.find(".so.") != std::string::npos;
#endif
}

hipdnnCacheStoreAddress_t makeAddress(const CacheAddress& address)
{
    hipdnnCacheStoreAddress_t out{};
    out.name_space = address.nameSpace.data();
    out.name_space_size = address.nameSpace.size();
    std::memcpy(out.digest, address.digest.data(), HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
    out.pinned = address.pinned ? 1U : 0U;
    return out;
}

StoreUsage fromPluginUsage(const hipdnnCacheStoreUsage_t& u)
{
    StoreUsage out;
    out.rotatingBytes = u.rotating_bytes;
    out.rotatingEntries = u.rotating_entries;
    out.pinnedBytes = u.pinned_bytes;
    out.pinnedEntries = u.pinned_entries;
    return out;
}

struct MergeCallbackContext
{
    const MergeResolver* resolver = nullptr;
    std::optional<std::vector<uint8_t>> produced;
};

int mergeResolveTrampoline(void* contextPtr,
                           int hasExisting,
                           const void* existingData,
                           size_t existingSize,
                           const void** outData,
                           size_t* outSize) noexcept
{
    try
    {
        auto& ctx = *static_cast<MergeCallbackContext*>(contextPtr);
        std::optional<std::vector<uint8_t>> existing;
        if(hasExisting != 0)
        {
            const auto* bytes = static_cast<const uint8_t*>(existingData);
            existing = (bytes != nullptr && existingSize > 0)
                           ? std::vector<uint8_t>(bytes, bytes + existingSize)
                           : std::vector<uint8_t>{};
        }
        ctx.produced = (*ctx.resolver)(existing);
        if(!ctx.produced.has_value())
        {
            *outData = nullptr;
            *outSize = 0;
            return 0;
        }
        *outData = ctx.produced->empty() ? nullptr : ctx.produced->data();
        *outSize = ctx.produced->size();
        return 1;
    }
    catch(...)
    {
        return -1;
    }
}

int enumerateSinkTrampoline(void* contextPtr,
                            const uint8_t digest[HIPDNN_CACHE_PLUGIN_DIGEST_BYTES]) noexcept
{
    try
    {
        auto& out = *static_cast<std::vector<Sha256Digest>*>(contextPtr);
        Sha256Digest copy{};
        std::memcpy(copy.data(), digest, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
        out.push_back(copy);
        return 1;
    }
    catch(...)
    {
        return 0;
    }
}

/// Adapts a `hipdnnCacheStoreTable_t` to `ICacheStore`, enforcing C4, the C6 `READ_ONLY` latch,
/// the `redactStoreUrl` description fallback, and the process-exit short-circuit (§8.3).
class PluginCacheStoreAdapter final : public ICacheStore
{
public:
    PluginCacheStoreAdapter(hipdnnCacheStoreTable_t table,
                            std::string fallbackDescription,
                            bool openedWritable,
                            CacheStorePluginManager::ExitCheck exitCheck)
        : _table(table)
        , _fallbackDescription(std::move(fallbackDescription))
        , _exitCheck(std::move(exitCheck))
        , _latchedReadOnly(!openedWritable
                           || (_table.capabilities & HIPDNN_CACHE_STORE_CAP_WRITABLE) == 0
                           || _table.put == nullptr || _table.remove == nullptr)
    {
    }

    ~PluginCacheStoreAdapter() override
    {
        if(!isExiting() && _table.destroy != nullptr)
        {
            _table.destroy(_table.user_data);
        }
    }

    PluginCacheStoreAdapter(const PluginCacheStoreAdapter&) = delete;
    PluginCacheStoreAdapter& operator=(const PluginCacheStoreAdapter&) = delete;

    std::string describe() const override
    {
        if(!isExiting() && _table.describe != nullptr)
        {
            const char* text = _table.describe(_table.user_data);
            if(text != nullptr && text[0] != '\0')
            {
                return text;
            }
        }
        return _fallbackDescription;
    }

    StoreCapabilities capabilities() const override
    {
        StoreCapabilities caps;
        const uint32_t raw = _table.capabilities;
        caps.writable = !_latchedReadOnly.load(std::memory_order_acquire)
                        && (raw & HIPDNN_CACHE_STORE_CAP_WRITABLE) != 0 && _table.put != nullptr
                        && _table.remove != nullptr;
        caps.persistent = (raw & HIPDNN_CACHE_STORE_CAP_PERSISTENT) != 0;
        caps.sharedReadSafe = (raw & HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE) != 0;
        caps.sharedWriteSafe = (raw & HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE) != 0;
        caps.enumerable
            = (raw & HIPDNN_CACHE_STORE_CAP_ENUMERABLE) != 0 && _table.enumerate != nullptr;
        caps.atomicMerge
            = (raw & HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE) != 0 && _table.merge != nullptr;
        return caps;
    }

    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
    {
        if(isExiting())
        {
            return StoreStatus::MISS;
        }
        try
        {
            const auto cAddr = makeAddress(address);
            hipdnnCacheStoreValue_t value{};
            const auto raw = _table.get(_table.user_data, &cAddr, &value);
            if(raw != HIPDNN_CACHE_STORE_OK)
            {
                return mapStatus(raw);
            }
            struct ValueReleaser
            {
                const hipdnnCacheStoreTable_t& table;
                void* context;
                ~ValueReleaser()
                {
                    table.release(table.user_data, context);
                }
            } releaser{_table, value.release_context};

            if(value.size == 0)
            {
                out.clear();
            }
            else if(value.data == nullptr)
            {
                return StoreStatus::FAILED;
            }
            else
            {
                const auto* bytes = static_cast<const uint8_t*>(value.data);
                out.assign(bytes, bytes + value.size);
            }
            return StoreStatus::OK;
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
    }

    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_latchedReadOnly.load(std::memory_order_acquire) || _table.put == nullptr)
        {
            return StoreStatus::READ_ONLY;
        }
        try
        {
            const auto cAddr = makeAddress(address);
            const auto cMode = mode == PutMode::IF_ABSENT ? HIPDNN_CACHE_STORE_PUT_IF_ABSENT
                                                          : HIPDNN_CACHE_STORE_PUT_REPLACE;
            return mapStatus(_table.put(_table.user_data, &cAddr, framed.data, framed.size, cMode));
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
    }

    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_latchedReadOnly.load(std::memory_order_acquire))
        {
            return StoreStatus::READ_ONLY;
        }
        if(_table.merge == nullptr
           || (_table.capabilities & HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE) == 0)
        {
            return StoreStatus::UNSUPPORTED;
        }
        try
        {
            const auto cAddr = makeAddress(address);
            MergeCallbackContext ctx{&resolve, std::nullopt};
            return mapStatus(_table.merge(_table.user_data, &cAddr, &mergeResolveTrampoline, &ctx));
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
    }

    StoreStatus remove(const CacheAddress& address) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_latchedReadOnly.load(std::memory_order_acquire) || _table.remove == nullptr)
        {
            return StoreStatus::READ_ONLY;
        }
        try
        {
            const auto cAddr = makeAddress(address);
            return mapStatus(_table.remove(_table.user_data, &cAddr));
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
    }

    void touch(const CacheAddress& address) override
    {
        if(isExiting() || _latchedReadOnly.load(std::memory_order_acquire)
           || _table.touch == nullptr)
        {
            return;
        }
        const auto cAddr = makeAddress(address);
        _table.touch(_table.user_data, &cAddr);
    }

    StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_table.enumerate == nullptr
           || (_table.capabilities & HIPDNN_CACHE_STORE_CAP_ENUMERABLE) == 0)
        {
            return StoreStatus::UNSUPPORTED;
        }
        try
        {
            out.clear();
            return mapStatus(_table.enumerate(_table.user_data,
                                              nameSpace.data(),
                                              nameSpace.size(),
                                              &enumerateSinkTrampoline,
                                              &out));
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
    }

    StoreStatus usage(StoreUsage& out) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_table.usage == nullptr)
        {
            return StoreStatus::UNSUPPORTED;
        }
        hipdnnCacheStoreUsage_t cUsage{};
        const auto status = mapStatus(_table.usage(_table.user_data, &cUsage));
        if(status == StoreStatus::OK)
        {
            out = fromPluginUsage(cUsage);
        }
        return status;
    }

    StoreStatus prune(const PruneTarget& target, PruneResult& result) override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_latchedReadOnly.load(std::memory_order_acquire))
        {
            return StoreStatus::READ_ONLY;
        }
        if(_table.prune == nullptr)
        {
            return StoreStatus::UNSUPPORTED;
        }
        hipdnnCacheStorePruneTarget_t cTarget{};
        cTarget.max_bytes = target.maxBytes;
        cTarget.max_entries = target.maxEntries;
        cTarget.pinned_max_bytes = target.pinnedMaxBytes;
        cTarget.pinned_max_entries = target.pinnedMaxEntries;
        hipdnnCacheStorePruneResult_t cResult{};
        const auto status = mapStatus(_table.prune(_table.user_data, &cTarget, &cResult));
        if(status == StoreStatus::OK)
        {
            result.removedEntries = cResult.removed_entries;
            result.removedBytes = cResult.removed_bytes;
            result.remainingKnown = cResult.remaining_known != 0;
            if(result.remainingKnown)
            {
                result.remaining = fromPluginUsage(cResult.remaining);
            }
        }
        return status;
    }

    StoreStatus clear() override
    {
        if(isExiting())
        {
            return StoreStatus::FAILED;
        }
        if(_latchedReadOnly.load(std::memory_order_acquire))
        {
            return StoreStatus::READ_ONLY;
        }
        if(_table.clear == nullptr)
        {
            return StoreStatus::UNSUPPORTED;
        }
        return mapStatus(_table.clear(_table.user_data));
    }

private:
    bool isExiting() const
    {
        return _exitCheck && _exitCheck();
    }

    StoreStatus mapStatus(hipdnnCacheStoreStatus_t raw)
    {
        switch(raw)
        {
        case HIPDNN_CACHE_STORE_OK:
            return StoreStatus::OK;
        case HIPDNN_CACHE_STORE_MISS:
            return StoreStatus::MISS;
        case HIPDNN_CACHE_STORE_EXISTS:
            return StoreStatus::EXISTS;
        case HIPDNN_CACHE_STORE_READ_ONLY:
            _latchedReadOnly.store(true, std::memory_order_release);
            return StoreStatus::READ_ONLY;
        case HIPDNN_CACHE_STORE_UNSUPPORTED:
            return StoreStatus::UNSUPPORTED;
        case HIPDNN_CACHE_STORE_TIMEOUT:
            return StoreStatus::TIMEOUT;
        case HIPDNN_CACHE_STORE_FAILED:
        default:
            return StoreStatus::FAILED;
        }
    }

    hipdnnCacheStoreTable_t _table;
    std::string _fallbackDescription;
    CacheStorePluginManager::ExitCheck _exitCheck;
    std::atomic<bool> _latchedReadOnly;
};

} // namespace

std::string parseStoreScheme(std::string_view url)
{
    const auto sep = url.find("://");
    if(sep == std::string_view::npos || sep == 0)
    {
        return {};
    }
    auto scheme = toLower(std::string(url.substr(0, sep)));
    return isValidScheme(scheme) ? scheme : std::string{};
}

std::vector<std::filesystem::path> resolveCacheStorePluginPaths()
{
    const auto env = getSecureEnv("HIPDNN_CACHE_PLUGIN_DIR");
    if(!env.empty())
    {
        std::vector<std::filesystem::path> paths;
        size_t start = 0;
        while(start <= env.size())
        {
            const auto end = std::min(env.find(';', start), env.size());
            const auto item = trim(env.substr(start, end - start));
            if(!item.empty())
            {
                paths.emplace_back(item);
            }
            start = end + 1;
        }
        return paths;
    }

    const auto moduleDir = platform_utilities::getCurrentModuleDirectory();
    const auto direct = moduleDir / "hipdnn_plugins" / "cache";
    std::error_code ec;
    if(std::filesystem::is_directory(direct, ec) && !ec)
    {
        return {direct};
    }
#if !defined(_WIN32)
    // Static test/tool binaries in `<prefix>/bin/` sit beside `<prefix>/lib/hipdnn_plugins/cache/`.
    if(moduleDir.filename() == "bin")
    {
        const auto siblingLib = moduleDir.parent_path() / "lib" / "hipdnn_plugins" / "cache";
        if(std::filesystem::is_directory(siblingLib, ec) && !ec)
        {
            return {siblingLib};
        }
    }
#endif
    return {direct};
}

CacheStorePluginManager& CacheStorePluginManager::defaultInstance()
{
    registerProcessExitFlag();
    static auto* s_instance
        = new CacheStorePluginManager({}, defaultExitCheck, defaultBackoffOptions);
    s_instance->_dynamicEnvPaths = true;
    return *s_instance;
}

CacheStorePluginManager::CacheStorePluginManager(std::vector<std::filesystem::path> searchPaths,
                                                 ExitCheck exitCheck,
                                                 BackoffFactory backoffFactory)
    : _fixedPaths(std::move(searchPaths))
    , _exitCheck(exitCheck ? std::move(exitCheck) : ExitCheck{defaultExitCheck})
    , _backoffFactory(backoffFactory ? std::move(backoffFactory)
                                     : BackoffFactory{defaultBackoffOptions})
{
    registerProcessExitFlag();
}

CacheStorePluginManager::PathSetRegistry&
    CacheStorePluginManager::ensureLoaded(const std::vector<std::filesystem::path>& paths)
{
    if(const auto found = _registries.find(paths); found != _registries.end())
    {
        return found->second;
    }

    PathSetRegistry registry;
    std::set<std::filesystem::path> candidateFiles;
    const auto moduleDir = platform_utilities::getCurrentModuleDirectory();
    for(const auto& rawPath : paths)
    {
        std::error_code ec;
        auto resolved = rawPath.is_relative() ? (moduleDir / rawPath) : rawPath;
        if(std::filesystem::is_regular_file(resolved, ec) && !ec)
        {
            candidateFiles.insert(resolved);
            continue;
        }
        if(std::filesystem::is_directory(resolved, ec) && !ec)
        {
            for(const auto& entry : std::filesystem::directory_iterator(resolved, ec))
            {
                if(ec)
                {
                    break;
                }
                if(entry.is_regular_file(ec) && !ec && isSharedLibraryCandidate(entry.path()))
                {
                    candidateFiles.insert(entry.path());
                }
            }
        }
    }

    for(const auto& file : candidateFiles)
    {
        const auto* loaded = ImmortalPluginPool::instance().load(file);
        if(loaded == nullptr)
        {
            continue;
        }
        for(const auto& scheme : loaded->schemes)
        {
            if(const auto existing = registry.schemes.find(scheme);
               existing != registry.schemes.end())
            {
                HIPDNN_BACKEND_LOG_WARN(
                    "unified cache: plugin '{}' claims scheme '{}', already registered by '{}'; "
                    "skipping duplicate scheme",
                    loaded->name,
                    scheme,
                    existing->second.pluginName);
                continue;
            }
            registry.schemes.emplace(scheme, SchemeEntry{loaded->name, loaded});
        }
    }

    return _registries.emplace(paths, std::move(registry)).first->second;
}

bool CacheStorePluginManager::hasSchemeForUrl(std::string_view url)
{
    const auto scheme = parseStoreScheme(url);
    if(scheme.empty() || scheme == "file")
    {
        return false;
    }
    const auto paths = _dynamicEnvPaths ? resolveCacheStorePluginPaths() : _fixedPaths;
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto& registry = ensureLoaded(paths);
    return registry.schemes.find(scheme) != registry.schemes.end();
}

std::unique_ptr<ICacheStore> CacheStorePluginManager::open(const std::string& url, bool writable)
{
    if(_exitCheck && _exitCheck())
    {
        return nullptr;
    }
    const auto scheme = parseStoreScheme(url);
    if(scheme.empty() || scheme == "file")
    {
        return nullptr;
    }

    const LoadedCachePlugin* plugin = nullptr;
    {
        const auto paths = _dynamicEnvPaths ? resolveCacheStorePluginPaths() : _fixedPaths;
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto& registry = ensureLoaded(paths);
        const auto found = registry.schemes.find(scheme);
        if(found == registry.schemes.end())
        {
            return nullptr;
        }
        plugin = static_cast<const LoadedCachePlugin*>(found->second.libraryToken);
    }

    hipdnnCacheStoreTable_t table{};
    table.struct_size = sizeof(table);
    const auto status = plugin->openStore(url.c_str(), writable ? 1 : 0, &table);
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        HIPDNN_BACKEND_LOG_WARN("unified cache: plugin '{}' could not open {}: {} ({})",
                                plugin->name,
                                redactStoreUrl(url),
                                toString(status),
                                plugin->lastError());
        return nullptr;
    }

    if(table.version != HIPDNN_CACHE_STORE_TABLE_VERSION
       || table.struct_size < sizeof(hipdnnCacheStoreTable_t) || table.get == nullptr
       || table.release == nullptr)
    {
        if(table.struct_size >= sizeof(hipdnnCacheStoreTable_t) && table.destroy != nullptr)
        {
            table.destroy(table.user_data);
        }
        HIPDNN_BACKEND_LOG_WARN("unified cache: plugin '{}' returned an invalid store table for {}",
                                plugin->name,
                                redactStoreUrl(url));
        return nullptr;
    }

    auto adapter = std::make_unique<PluginCacheStoreAdapter>(
        table, "plugin store " + redactStoreUrl(url), writable, _exitCheck);
    return std::make_unique<BackoffCacheStore>(std::move(adapter), _backoffFactory());
}

} // namespace hipdnn_backend::cache
