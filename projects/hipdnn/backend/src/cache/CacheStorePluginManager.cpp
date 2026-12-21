// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheStorePluginManager.hpp"

#include "HipdnnException.hpp"
#include "PlatformUtils.hpp"
#include "cache/CacheConfig.hpp"
#include "logging/Logging.hpp"
#include "plugin/PluginCore.hpp"
#include "plugin/SharedLibrary.hpp"

#include <hipdnn_backend/version.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/CachePluginApi.h>
#include <hipdnn_plugin_sdk/PluginDataTypeHelpers.hpp>
#include <hipdnn_plugin_sdk/version.h>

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

std::atomic<bool> sProcessExiting{false};

void markProcessExiting()
{
    sProcessExiting.store(true, std::memory_order_release);
}

void registerProcessExitFlag()
{
    std::atexit(&markProcessExiting);
}

void registerInitialProcessExitFlag()
{
    static const bool s_registered = [] {
        registerProcessExitFlag();
        return true;
    }();
    (void)s_registered;
}

bool defaultExitCheck()
{
    return sProcessExiting.load(std::memory_order_acquire)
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
class LoadedCachePlugin final : public plugin::PluginBase
{
public:
    explicit LoadedCachePlugin(plugin::SharedLibrary&& lib)
        : PluginBase(std::move(lib))
    {
        if(type() != HIPDNN_PLUGIN_TYPE_CACHE)
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "expected HIPDNN_PLUGIN_TYPE_CACHE, got "
                                      + std::string(toString(type())));
        }
        if(cachedName().empty())
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "plugin name is empty");
        }

        // CachePluginApi.h requires hipdnnPluginGetApiVersion() matching HIPDNN_CACHE_API_VERSION_MAJOR.
        (void)_lib.getSymbol<hipdnnPluginStatus_t (*)(const char**)>("hipdnnPluginGetApiVersion");
        _apiVersion = std::string(apiVersion());
        const hipdnn_data_sdk::utilities::Version parsedApi{_apiVersion};
        if(parsedApi.major != HIPDNN_CACHE_API_VERSION_MAJOR)
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "cache plugin API version '" + _apiVersion
                                      + "' does not match expected major version "
                                      + std::to_string(HIPDNN_CACHE_API_VERSION_MAJOR));
        }

        _version = std::string(version());
        _getSchemes = _lib.getSymbol<decltype(_getSchemes)>("hipdnnCachePluginGetSchemes");
        _openStore = _lib.getSymbol<decltype(_openStore)>("hipdnnCachePluginOpen");

        const char* rawSchemes = nullptr;
        invokePluginFunction("get cache plugin schemes", _getSchemes, &rawSchemes);
        if(rawSchemes == nullptr)
        {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "hipdnnCachePluginGetSchemes returned null");
        }
        _schemes = splitSchemes(rawSchemes);

        (void)setLoggingCallback(logging::backendLoggingCallback);
    }

    const std::filesystem::path& libraryPath() const
    {
        return _lib.libraryPath();
    }

    const std::string& pluginVersion() const
    {
        return _version;
    }

    const std::string& pluginApiVersion() const
    {
        return _apiVersion;
    }

    const std::vector<std::string>& schemes() const
    {
        return _schemes;
    }

    hipdnnPluginStatus_t
        openStore(const char* url, bool writable, hipdnnCacheStoreTable_t* table) const
    {
        static_assert(sizeof(hipdnnCachePluginOpenOptions_t)
                          == HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE,
                      "hipdnnCachePluginOpenOptions_t grew: update initialization");
        hipdnnCachePluginOpenOptions_t options{};
        options.struct_size = sizeof(options);
        options.url = url;
        options.flags = writable ? HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE : 0U;
        options.reserved = 0U;
        const auto status = _openStore(&options, table);
        std::call_once(_postOpenExitRegistered, &registerProcessExitFlag);
        return status;
    }

private:
    std::string _version;
    std::string _apiVersion;
    std::vector<std::string> _schemes;
    hipdnnPluginStatus_t (*_getSchemes)(const char**) = nullptr;
    hipdnnPluginStatus_t (*_openStore)(const hipdnnCachePluginOpenOptions_t*,
                                       hipdnnCacheStoreTable_t*)
        = nullptr;
    mutable std::once_flag _postOpenExitRegistered;
};

class ImmortalPluginPool
{
public:
    static ImmortalPluginPool& instance()
    {
        static auto* s_pool = new ImmortalPluginPool();
        return *s_pool;
    }

    const LoadedCachePlugin* load(const std::filesystem::path& filePath,
                                  const std::filesystem::path& canonical)
    {
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            if(const auto found = _byPath.find(canonical); found != _byPath.end())
            {
                return found->second.get();
            }
        }

        // Loading, probing and even unloading a racing candidate can run plugin or user code.
        // Only publish under the lock; try_emplace leaves a losing candidate owned by this frame.
        try
        {
            plugin::SharedLibrary lib(filePath);
            // Register after dlopen so sProcessExiting is set before this DSO's static destructors run.
            registerProcessExitFlag();
            auto loaded = std::make_unique<LoadedCachePlugin>(std::move(lib));
            const auto* ptr = loaded.get();
            {
                const std::lock_guard<std::mutex> lock(_mutex);
                const auto [it, inserted] = _byPath.try_emplace(ptr->libraryPath());
                if(!inserted)
                {
                    return it->second.get();
                }
                it->second.swap(loaded);
            }
            // Read the current level after publication so a concurrent update cannot miss us.
            hipdnnSeverity_t level{};
            logging::getGlobalLogLevel(level);
            (void)ptr->setLogLevel(level);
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

    void setPluginLogLevel(hipdnnSeverity_t level)
    {
        std::vector<const LoadedCachePlugin*> plugins;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            plugins.reserve(_byPath.size());
            for(const auto& entry : _byPath)
            {
                plugins.push_back(entry.second.get());
            }
        }
        for(const auto* loaded : plugins)
        {
            (void)loaded->setLogLevel(level);
        }
    }

private:
    std::mutex _mutex;
    std::map<std::filesystem::path, std::unique_ptr<LoadedCachePlugin>> _byPath;
};

bool isSharedLibraryCandidate(const std::filesystem::path& path)
{
    return path.extension() == hipdnn_data_sdk::utilities::SHARED_LIB_EXT;
}

static_assert(sizeof(hipdnnCacheStoreAddress_t) == HIPDNN_CACHE_STORE_ADDRESS_V1_SIZE,
              "hipdnnCacheStoreAddress_t grew: update initialization");
static_assert(sizeof(hipdnnCacheStoreValue_t) == HIPDNN_CACHE_STORE_VALUE_V1_SIZE,
              "hipdnnCacheStoreValue_t grew: update initialization and validation");
static_assert(sizeof(hipdnnCacheStoreUsage_t) == HIPDNN_CACHE_STORE_USAGE_V1_SIZE,
              "hipdnnCacheStoreUsage_t grew: update initialization and validation");
static_assert(sizeof(hipdnnCacheStorePruneTarget_t) == HIPDNN_CACHE_STORE_PRUNE_TARGET_V1_SIZE,
              "hipdnnCacheStorePruneTarget_t grew: update initialization");
static_assert(sizeof(hipdnnCacheStorePruneResult_t) == HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE,
              "hipdnnCacheStorePruneResult_t grew: update initialization and validation");

hipdnnCacheStoreAddress_t makeAddress(const CacheAddress& address)
{
    hipdnnCacheStoreAddress_t out{};
    out.struct_size = sizeof(out);
    out.name_space = address.nameSpace.data();
    out.name_space_size = address.nameSpace.size();
    std::memcpy(out.digest, address.digest.data(), HIPDNN_CACHE_STORE_DIGEST_SIZE);
    out.pinned = address.pinned ? 1U : 0U;
    out.reserved = 0U;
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
    const MergeResolver& resolver;
    // Each retry lends another buffer until merge returns. Moving the vectors on growth
    // transfers their allocations without invalidating the byte pointers held by the plugin.
    std::vector<std::vector<uint8_t>> produced;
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
        auto result = ctx.resolver(existing);
        if(!result)
        {
            *outData = nullptr;
            *outSize = 0;
            return 0;
        }
        const auto& bytes = ctx.produced.emplace_back(std::move(*result));
        *outData = bytes.empty() ? nullptr : bytes.data();
        *outSize = bytes.size();
        return 1;
    }
    catch(...)
    {
        return -1;
    }
}

struct EnumerateCallbackContext
{
    std::vector<Sha256Digest>* out = nullptr;
    bool failed = false;
};

int enumerateSinkTrampoline(void* contextPtr, const uint8_t* digest) noexcept
{
    auto& ctx = *static_cast<EnumerateCallbackContext*>(contextPtr);
    if(digest == nullptr)
    {
        ctx.failed = true;
        return 0;
    }
    try
    {
        Sha256Digest copy{};
        std::memcpy(copy.data(), digest, HIPDNN_CACHE_STORE_DIGEST_SIZE);
        ctx.out->push_back(copy);
        return 1;
    }
    catch(...)
    {
        ctx.failed = true;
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
                           || _table.put == nullptr
                           || _table.remove == nullptr
                           // C7: the core must be able to measure and bound a writable store.
                           || _table.usage == nullptr || _table.prune == nullptr)
    {
    }

    ~PluginCacheStoreAdapter() override
    {
        try
        {
            if(!isExiting() && _table.destroy != nullptr)
            {
                _table.destroy(_table.user_data);
            }
        }
        catch(...) // NOLINT(bugprone-empty-catch)
        {
        }
    }

    PluginCacheStoreAdapter(const PluginCacheStoreAdapter&) = delete;
    PluginCacheStoreAdapter& operator=(const PluginCacheStoreAdapter&) = delete;

    std::string describe() const override
    {
        try
        {
            if(!isExiting() && _table.describe != nullptr)
            {
                const char* text = _table.describe(_table.user_data);
                if(text != nullptr && text[0] != '\0')
                {
                    return text;
                }
            }
        }
        catch(...) // NOLINT(bugprone-empty-catch)
        {
        }
        return _fallbackDescription;
    }

    StoreCapabilities capabilities() const override
    {
        StoreCapabilities caps;
        const uint32_t raw = _table.capabilities;
        caps.writable = !_latchedReadOnly.load(std::memory_order_acquire);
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
            value.struct_size = sizeof(value);
            const auto raw = _table.get(_table.user_data, &cAddr, &value);
            if(raw != HIPDNN_CACHE_STORE_OK)
            {
                return mapStatus(raw);
            }
            const struct ValueReleaser
            {
                const hipdnnCacheStoreTable_t& table;
                void* context;
                ~ValueReleaser()
                {
                    table.release(table.user_data, context);
                }
            } releaser{_table, value.release_context};

            if(value.struct_size < HIPDNN_CACHE_STORE_VALUE_V1_SIZE)
            {
                return StoreStatus::FAILED;
            }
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
        if(_latchedReadOnly.load(std::memory_order_acquire))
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
            MergeCallbackContext ctx{resolve, {}};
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
        if(_latchedReadOnly.load(std::memory_order_acquire))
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
        try
        {
            const auto cAddr = makeAddress(address);
            _table.touch(_table.user_data, &cAddr);
        }
        catch(...) // NOLINT(bugprone-empty-catch)
        {
        }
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
            EnumerateCallbackContext ctx{&out, false};
            const auto raw = _table.enumerate(_table.user_data,
                                              nameSpace.data(),
                                              nameSpace.size(),
                                              &enumerateSinkTrampoline,
                                              &ctx);
            return ctx.failed ? StoreStatus::FAILED : mapStatus(raw);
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
        try
        {
            hipdnnCacheStoreUsage_t cUsage{};
            cUsage.struct_size = sizeof(cUsage);
            const auto status = mapStatus(_table.usage(_table.user_data, &cUsage));
            if(status != StoreStatus::OK)
            {
                return status;
            }
            if(cUsage.struct_size < HIPDNN_CACHE_STORE_USAGE_V1_SIZE)
            {
                return StoreStatus::FAILED;
            }
            out = fromPluginUsage(cUsage);
            return StoreStatus::OK;
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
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
        try
        {
            hipdnnCacheStorePruneTarget_t cTarget{};
            cTarget.struct_size = sizeof(cTarget);
            cTarget.max_bytes = target.maxBytes;
            cTarget.max_entries = target.maxEntries;
            cTarget.pinned_max_bytes = target.pinnedMaxBytes;
            cTarget.pinned_max_entries = target.pinnedMaxEntries;
            hipdnnCacheStorePruneResult_t cResult{};
            cResult.struct_size = sizeof(cResult);
            hipdnnCacheStoreUsage_t cRemaining{};
            cRemaining.struct_size = sizeof(cRemaining);
            const auto status
                = mapStatus(_table.prune(_table.user_data, &cTarget, &cResult, &cRemaining));
            if(status != StoreStatus::OK)
            {
                return status;
            }
            if(cResult.struct_size < HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE
               || (cResult.remaining_known != 0
                   && cRemaining.struct_size < HIPDNN_CACHE_STORE_USAGE_V1_SIZE))
            {
                return StoreStatus::FAILED;
            }
            result.removedEntries = cResult.removed_entries;
            result.removedBytes = cResult.removed_bytes;
            result.remainingKnown = cResult.remaining_known != 0;
            if(result.remainingKnown)
            {
                result.remaining = fromPluginUsage(cRemaining);
            }
            return StoreStatus::OK;
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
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
        try
        {
            return mapStatus(_table.clear(_table.user_data));
        }
        catch(...)
        {
            return StoreStatus::FAILED;
        }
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
    const auto scheme = toLower(std::string(url.substr(0, sep)));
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
    // Static test/tool binaries in `<prefix>/bin/` sit beside `<prefix>/{lib,lib64}/hipdnn_plugins/cache/`.
    if(moduleDir.filename() == "bin")
    {
        for(const char* libSubdir : {"lib", "lib64"})
        {
            const auto siblingLib
                = moduleDir.parent_path() / libSubdir / "hipdnn_plugins" / "cache";
            if(std::filesystem::is_directory(siblingLib, ec) && !ec)
            {
                return {siblingLib};
            }
        }
    }
#endif
    return {direct};
}

void CacheStorePluginManager::setPluginLogLevel(hipdnnSeverity_t level)
{
    ImmortalPluginPool::instance().setPluginLogLevel(level);
}

CacheStorePluginManager& CacheStorePluginManager::defaultInstance()
{
    registerInitialProcessExitFlag();
    static auto* s_instance = new CacheStorePluginManager(
        {}, defaultExitCheck, defaultBackoffOptions, /*dynamicEnvPaths=*/true);
    return *s_instance;
}

CacheStorePluginManager::CacheStorePluginManager(std::vector<std::filesystem::path> searchPaths,
                                                 ExitCheck exitCheck,
                                                 BackoffFactory backoffFactory,
                                                 bool dynamicEnvPaths)
    : _dynamicEnvPaths(dynamicEnvPaths)
    , _fixedPaths(std::move(searchPaths))
    , _exitCheck(exitCheck ? std::move(exitCheck) : ExitCheck{defaultExitCheck})
    , _backoffFactory(backoffFactory ? std::move(backoffFactory)
                                     : BackoffFactory{defaultBackoffOptions})
{
    registerInitialProcessExitFlag();
}

std::vector<std::filesystem::path> CacheStorePluginManager::effectiveSearchPaths()
{
    if(!_dynamicEnvPaths)
    {
        return _fixedPaths;
    }
    std::vector<std::filesystem::path> custom;
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        custom.assign(_customPaths.begin(), _customPaths.end());
        if(_loadingMode == HIPDNN_PLUGIN_LOADING_ABSOLUTE)
        {
            return custom;
        }
    }
    // Resolving the module directory may itself need the OS loader lock.
    auto result = resolveCacheStorePluginPaths();
    for(auto& path : custom)
    {
        if(std::find(result.begin(), result.end(), path) == result.end())
        {
            result.push_back(std::move(path));
        }
    }
    return result;
}

void CacheStorePluginManager::setPluginPaths(const std::vector<std::filesystem::path>& pluginPaths,
                                             hipdnnPluginLoadingMode_ext_t loadingMode,
                                             bool hasActiveHandles)
{
    if(loadingMode != HIPDNN_PLUGIN_LOADING_ADDITIVE
       && loadingMode != HIPDNN_PLUGIN_LOADING_ABSOLUTE)
    {
        throw HipdnnException(HIPDNN_STATUS_BAD_PARAM,
                              "Invalid plugin loading mode for cache plugins.");
    }
    const std::set<std::filesystem::path> incoming(pluginPaths.begin(), pluginPaths.end());
    const std::lock_guard<std::mutex> lock(_mutex);
    if(_loadingMode == loadingMode && _customPaths == incoming)
    {
        return;
    }
    std::set<std::filesystem::path> nextPaths = _customPaths;
    if(loadingMode == HIPDNN_PLUGIN_LOADING_ABSOLUTE)
    {
        nextPaths = incoming;
    }
    else
    {
        nextPaths.insert(incoming.begin(), incoming.end());
    }
    if(hasActiveHandles)
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Cannot set cache plugin paths with an active handle.");
    }
    _loadingMode = loadingMode;
    _customPaths = std::move(nextPaths);
    _pathConfigRevision.fetch_add(1, std::memory_order_release);
}

uint64_t CacheStorePluginManager::pathConfigRevision() const noexcept
{
    return _pathConfigRevision.load(std::memory_order_acquire);
}

const CacheStorePluginManager::PathSetRegistry& CacheStorePluginManager::ensureLoaded()
{
    auto paths = effectiveSearchPaths();
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        if(const auto found = _registries.find(paths); found != _registries.end())
        {
            return found->second;
        }
    }

    // A loader diagnostic or a plugin initializer can re-enter before publication. Do not
    // recurse into the loader or cache a partial result. Other threads can discover normally.
    thread_local bool s_discovering = false;
    if(s_discovering)
    {
        static const PathSetRegistry s_empty;
        return s_empty;
    }
    s_discovering = true;
    const struct DiscoveryGuard
    {
        ~DiscoveryGuard()
        {
            s_discovering = false;
        }
    } guard;

    std::vector<std::filesystem::path> candidateFiles;
    const auto moduleDir = platform_utilities::getCurrentModuleDirectory();
    for(const auto& rawPath : paths)
    {
        std::error_code ec;
        const auto resolved = rawPath.is_relative() ? (moduleDir / rawPath) : rawPath;
        const auto decorated = plugin::detail::decoratedLibraryPath(resolved);
        if(decorated && std::filesystem::is_regular_file(*decorated, ec) && !ec)
        {
            candidateFiles.push_back(*decorated);
            continue;
        }
        if(std::filesystem::is_regular_file(resolved, ec) && !ec)
        {
            candidateFiles.push_back(resolved);
            continue;
        }
        if(std::filesystem::is_directory(resolved, ec) && !ec)
        {
            std::set<std::filesystem::path> dirEntries;
            for(std::filesystem::directory_iterator it(resolved, ec), end; !ec && it != end;
                it.increment(ec))
            {
                std::error_code entryEc;
                if(isSharedLibraryCandidate(it->path()) && it->is_regular_file(entryEc) && !entryEc)
                {
                    dirEntries.insert(it->path());
                }
            }
            candidateFiles.insert(candidateFiles.end(), dirEntries.begin(), dirEntries.end());
        }
    }

    struct DuplicateScheme
    {
        std::string_view pluginName;
        std::string_view scheme;
        std::string_view owner;
    };
    std::vector<DuplicateScheme> duplicates;
    PathSetRegistry registry;
    std::set<std::filesystem::path> seenCanonical;
    for(const auto& file : candidateFiles)
    {
        // SharedLibrary validates the requested extension before resolving symlinks. Keep
        // libfoo.so for loading even when the identity used for dedup is libfoo.so.1.2.
        if(!isSharedLibraryCandidate(file))
        {
            continue;
        }
        std::error_code ec;
        auto canonical = std::filesystem::weakly_canonical(file, ec);
        if(ec)
        {
            canonical = file;
        }
        if(!seenCanonical.insert(canonical).second)
        {
            continue;
        }
        const auto* loaded = ImmortalPluginPool::instance().load(file, canonical);
        if(loaded == nullptr || !registry.loadedFiles.insert(loaded->libraryPath()).second)
        {
            continue;
        }
        for(const auto& scheme : loaded->schemes())
        {
            if(const auto existing = registry.schemes.find(scheme);
               existing != registry.schemes.end())
            {
                duplicates.push_back({loaded->cachedName(), scheme, existing->second.pluginName});
                continue;
            }
            registry.schemes.emplace(scheme, SchemeEntry{loaded->cachedName(), loaded});
        }
    }

    const PathSetRegistry* published = nullptr;
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto [it, inserted] = _registries.try_emplace(std::move(paths), std::move(registry));
        if(!inserted)
        {
            return it->second;
        }
        published = &it->second;
    }
    // Only the publishing thread warns, and a synchronous callback sees the complete registry.
    for(const auto& duplicate : duplicates)
    {
        HIPDNN_BACKEND_LOG_WARN(
            "unified cache: plugin '{}' claims scheme '{}', already registered by '{}'; "
            "skipping duplicate scheme",
            duplicate.pluginName,
            duplicate.scheme,
            duplicate.owner);
    }
    return *published;
}

void CacheStorePluginManager::getLoadedPluginFiles(size_t* numPlugins,
                                                   char** pluginPaths,
                                                   size_t* maxStringLen)
{
    THROW_IF_FALSE(
        numPlugins != nullptr, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER, "numPlugins is null");
    THROW_IF_FALSE(
        maxStringLen != nullptr, HIPDNN_STATUS_BAD_PARAM_NULL_POINTER, "maxStringLen is null");

    const auto& registry = ensureLoaded();
    std::vector<std::string> pathStrings;
    size_t requiredLen = 0;
    pathStrings.reserve(registry.loadedFiles.size());
    for(const auto& file : registry.loadedFiles)
    {
        auto s = file.string();
        requiredLen = std::max(requiredLen, s.size() + 1);
        pathStrings.push_back(std::move(s));
    }

    if(pluginPaths == nullptr)
    {
        *numPlugins = pathStrings.size();
        *maxStringLen = requiredLen;
        return;
    }

    if(*numPlugins < pathStrings.size() || (!pathStrings.empty() && *maxStringLen < requiredLen))
    {
        throw HipdnnException(HIPDNN_STATUS_BAD_PARAM, "Insufficient buffer space provided.");
    }

    for(size_t i = 0; i < pathStrings.size(); ++i)
    {
        if(pluginPaths[i] == nullptr)
        {
            throw HipdnnException(HIPDNN_STATUS_BAD_PARAM, "A plugin path string buffer is null.");
        }
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
            pluginPaths[i], pathStrings[i].c_str(), *maxStringLen);
    }
    *numPlugins = pathStrings.size();
}

std::vector<CacheBackendDescriptor> CacheStorePluginManager::getBackendInfos()
{
    std::vector<CacheBackendDescriptor> infos;
    CacheBackendDescriptor builtIn;
    builtIn.schemes = "file";
    builtIn.pluginName = "hipdnn_backend";
    builtIn.pluginVersion = HIPDNN_BACKEND_VERSION_STRING;
    builtIn.apiVersion = HIPDNN_CACHE_API_VERSION;
    builtIn.isBuiltIn = true;
    infos.push_back(std::move(builtIn));

    struct PluginGroup
    {
        const LoadedCachePlugin* plugin = nullptr;
        std::vector<std::string> wonSchemes;
    };
    std::vector<PluginGroup> groups;
    const auto& registry = ensureLoaded();
    for(const auto& [scheme, entry] : registry.schemes)
    {
        const auto* loaded = static_cast<const LoadedCachePlugin*>(entry.libraryToken);
        const auto found
            = std::find_if(groups.begin(), groups.end(), [loaded](const PluginGroup& g) {
                  return g.plugin == loaded;
              });
        if(found == groups.end())
        {
            groups.push_back(PluginGroup{loaded, {scheme}});
        }
        else
        {
            found->wonSchemes.push_back(scheme);
        }
    }
    std::sort(groups.begin(), groups.end(), [](const PluginGroup& lhs, const PluginGroup& rhs) {
        return std::tie(lhs.plugin->cachedName(), lhs.plugin->libraryPath())
               < std::tie(rhs.plugin->cachedName(), rhs.plugin->libraryPath());
    });

    for(const auto& group : groups)
    {
        std::string joined;
        for(const auto& scheme : group.plugin->schemes())
        {
            if(std::find(group.wonSchemes.begin(), group.wonSchemes.end(), scheme)
               == group.wonSchemes.end())
            {
                continue;
            }
            if(!joined.empty())
            {
                joined.push_back(';');
            }
            joined.append(scheme);
        }
        if(joined.empty())
        {
            continue;
        }
        CacheBackendDescriptor desc;
        desc.schemes = std::move(joined);
        desc.pluginName = group.plugin->cachedName();
        desc.pluginVersion = group.plugin->pluginVersion();
        desc.apiVersion = group.plugin->pluginApiVersion();
        desc.isBuiltIn = false;
        infos.push_back(std::move(desc));
    }
    return infos;
}

bool CacheStorePluginManager::hasSchemeForUrl(std::string_view url)
{
    const auto scheme = parseStoreScheme(url);
    if(scheme.empty() || scheme == "file")
    {
        return false;
    }
    const auto& registry = ensureLoaded();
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

    const auto& registry = ensureLoaded();
    const auto found = registry.schemes.find(scheme);
    if(found == registry.schemes.end())
    {
        return nullptr;
    }
    const auto* plugin = static_cast<const LoadedCachePlugin*>(found->second.libraryToken);

    static_assert(sizeof(hipdnnCacheStoreTable_t) == HIPDNN_CACHE_STORE_TABLE_V1_SIZE,
                  "hipdnnCacheStoreTable_t grew: update prefix copy and validation");
    hipdnnCacheStoreTable_t rawTable{};
    rawTable.struct_size = sizeof(rawTable);
    const auto status = plugin->openStore(url.c_str(), writable, &rawTable);
    if(status != HIPDNN_PLUGIN_STATUS_SUCCESS)
    {
        // A plugin's last error may echo credentials or other secrets from the full URL.
        HIPDNN_BACKEND_LOG_WARN("unified cache: plugin '{}' could not open {}: {}",
                                plugin->cachedName(),
                                redactStoreUrl(url),
                                toString(status));
        return nullptr;
    }

    constexpr size_t K_DESTROY_END_OFFSET
        = offsetof(hipdnnCacheStoreTable_t, destroy) + sizeof(rawTable.destroy);
    if(rawTable.version < 1U || rawTable.struct_size < HIPDNN_CACHE_STORE_TABLE_V1_SIZE
       || rawTable.get == nullptr || rawTable.release == nullptr)
    {
        if(rawTable.version >= 1U && rawTable.struct_size >= K_DESTROY_END_OFFSET
           && rawTable.destroy != nullptr)
        {
            rawTable.destroy(rawTable.user_data);
        }
        HIPDNN_BACKEND_LOG_WARN("unified cache: plugin '{}' returned an invalid store table for {}",
                                plugin->cachedName(),
                                redactStoreUrl(url));
        return nullptr;
    }

    hipdnnCacheStoreTable_t table{};
    std::memcpy(&table, &rawTable, std::min(rawTable.struct_size, sizeof(table)));
    auto adapter = std::make_unique<PluginCacheStoreAdapter>(
        table, "plugin store " + redactStoreUrl(url), writable, _exitCheck);
    return std::make_unique<BackoffCacheStore>(std::move(adapter), _backoffFactory());
}

} // namespace hipdnn_backend::cache
