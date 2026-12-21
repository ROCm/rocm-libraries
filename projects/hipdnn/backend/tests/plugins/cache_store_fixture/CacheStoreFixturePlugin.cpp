// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/MemoryCacheStore.hpp"

#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/CachePluginApi.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace
{

thread_local std::string tLastError;

struct Bucket
{
    hipdnn_backend::cache::MemoryCacheStore store{"fixture"};
    std::atomic<int> calls{0};
    std::atomic<int> destroyCalls{0};
};
struct StoreInstance;

class BucketRegistry
{
public:
    static BucketRegistry& instance()
    {
        static auto* s_registry = new BucketRegistry();
        return *s_registry;
    }

    static std::shared_ptr<Bucket> get(const std::string& bucketKey)
    {
        auto& reg = instance();
        const std::lock_guard<std::mutex> lock(reg._mutex);
        auto& ptr = reg._buckets[bucketKey];
        if(!ptr)
        {
            ptr = std::make_shared<Bucket>();
        }
        return ptr;
    }

    static StoreInstance* track(std::unique_ptr<StoreInstance> inst)
    {
        auto& reg = instance();
        const std::lock_guard<std::mutex> lock(reg._mutex);
        auto* raw = inst.get();
        reg._liveInstances.emplace(raw, std::move(inst));
        return raw;
    }

    static void untrack(StoreInstance* raw)
    {
        auto& reg = instance();
        const std::lock_guard<std::mutex> lock(reg._mutex);
        reg._liveInstances.erase(raw);
    }

private:
    std::mutex _mutex;
    std::map<std::string, std::shared_ptr<Bucket>> _buckets;
    std::map<StoreInstance*, std::unique_ptr<StoreInstance>> _liveInstances;
};

std::string parseScheme(std::string_view url)
{
    const auto sep = url.find("://");
    return sep == std::string_view::npos
               ? std::string{}
               : hipdnn_data_sdk::utilities::toLower(std::string(url.substr(0, sep)));
}

/// Normalizes `<scheme>://authority/path?query` to `authority/path` so `testmem://b` and
/// `testro://b` share the same in-memory bucket.
std::string parseBucketKey(std::string_view url)
{
    const auto sep = url.find("://");
    auto rest = sep == std::string_view::npos ? url : url.substr(sep + 3);
    if(const auto q = rest.find('?'); q != std::string_view::npos)
    {
        rest = rest.substr(0, q);
    }
    if(const auto at = rest.find('@'); at != std::string_view::npos)
    {
        rest = rest.substr(at + 1);
    }
    return std::string(rest);
}

bool hasQueryFlag(std::string_view url, std::string_view flag)
{
    const auto q = url.find('?');
    if(q == std::string_view::npos)
    {
        return false;
    }
    const auto query = url.substr(q + 1);
    return query.find(flag) != std::string_view::npos;
}

bool validAddress(const hipdnnCacheStoreAddress_t* address)
{
    return address != nullptr && address->struct_size >= HIPDNN_CACHE_STORE_ADDRESS_V1_SIZE
           && address->reserved == 0U
           && (address->name_space != nullptr || address->name_space_size == 0U);
}

hipdnn_backend::cache::CacheAddress toAddress(const hipdnnCacheStoreAddress_t& addr)
{
    hipdnn_backend::cache::CacheAddress out;
    out.nameSpace = std::string_view(addr.name_space, addr.name_space_size);
    std::memcpy(out.digest.data(), addr.digest, HIPDNN_CACHE_STORE_DIGEST_SIZE);
    out.pinned = (addr.pinned != 0);
    return out;
}

hipdnnCacheStoreStatus_t toPluginStatus(hipdnn_backend::cache::StoreStatus status)
{
    switch(status)
    {
    case hipdnn_backend::cache::StoreStatus::OK:
        return HIPDNN_CACHE_STORE_OK;
    case hipdnn_backend::cache::StoreStatus::MISS:
        return HIPDNN_CACHE_STORE_MISS;
    case hipdnn_backend::cache::StoreStatus::EXISTS:
        return HIPDNN_CACHE_STORE_EXISTS;
    case hipdnn_backend::cache::StoreStatus::READ_ONLY:
        return HIPDNN_CACHE_STORE_READ_ONLY;
    case hipdnn_backend::cache::StoreStatus::UNSUPPORTED:
        return HIPDNN_CACHE_STORE_UNSUPPORTED;
    case hipdnn_backend::cache::StoreStatus::TIMEOUT:
        return HIPDNN_CACHE_STORE_TIMEOUT;
    default:
        return HIPDNN_CACHE_STORE_FAILED;
    }
}

struct StoreInstance
{
    std::shared_ptr<Bucket> bucket;
    std::string description;
    bool readOnly = false;
    bool flipReadOnlyOnWrite = false;
    bool forceTimeout = false;
    bool retryMerge = false;
    bool abortOnDestroy = false;
    bool badUsageShort = false;
    bool badValueShort = false;
    bool badPruneResultShort = false;
    bool badPruneRemainingShort = false;
};

hipdnnCacheStoreStatus_t
    storeGet(void* userData, const hipdnnCacheStoreAddress_t* address, hipdnnCacheStoreValue_t* out)
{
    if(!validAddress(address) || out == nullptr
       || out->struct_size < HIPDNN_CACHE_STORE_VALUE_V1_SIZE)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    const size_t callerSize = out->struct_size;
    const auto& inst = *static_cast<StoreInstance*>(userData);
    ++inst.bucket->calls;
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    std::vector<uint8_t> bytes;
    const auto status = inst.bucket->store.get(toAddress(*address), bytes);
    if(status != hipdnn_backend::cache::StoreStatus::OK)
    {
        return toPluginStatus(status);
    }
    auto* copy = new std::vector<uint8_t>(std::move(bytes));
    out->struct_size = inst.badValueShort ? (HIPDNN_CACHE_STORE_VALUE_V1_SIZE - 1)
                                          : std::min(callerSize, sizeof(*out));
    out->data = copy->empty() ? nullptr : copy->data();
    out->size = copy->size();
    out->release_context = copy;
    return HIPDNN_CACHE_STORE_OK;
}

void storeRelease(void* /*userData*/, void* releaseContext)
{
    delete static_cast<std::vector<uint8_t>*>(releaseContext);
}

hipdnnCacheStoreStatus_t storePut(void* userData,
                                  const hipdnnCacheStoreAddress_t* address,
                                  const void* data,
                                  size_t size,
                                  hipdnnCacheStorePutMode_t mode)
{
    if(!validAddress(address))
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    auto& inst = *static_cast<StoreInstance*>(userData);
    ++inst.bucket->calls;
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    const uint8_t emptyByte = 0;
    const auto* raw
        = (data != nullptr && size > 0) ? static_cast<const uint8_t*>(data) : &emptyByte;
    const auto putMode = mode == HIPDNN_CACHE_STORE_PUT_IF_ABSENT
                             ? hipdnn_backend::cache::PutMode::IF_ABSENT
                             : hipdnn_backend::cache::PutMode::REPLACE;
    return toPluginStatus(inst.bucket->store.put(toAddress(*address), {raw, size}, putMode));
}

hipdnnCacheStoreStatus_t storeRemove(void* userData, const hipdnnCacheStoreAddress_t* address)
{
    if(!validAddress(address))
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    auto& inst = *static_cast<StoreInstance*>(userData);
    ++inst.bucket->calls;
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    return toPluginStatus(inst.bucket->store.remove(toAddress(*address)));
}

void storeDestroy(void* userData)
{
    auto* inst = static_cast<StoreInstance*>(userData);
    if(inst->abortOnDestroy)
    {
        std::abort();
    }
    if(inst->bucket)
    {
        ++inst->bucket->destroyCalls;
    }
    BucketRegistry::untrack(inst);
}

hipdnnCacheStoreStatus_t storeMerge(void* userData,
                                    const hipdnnCacheStoreAddress_t* address,
                                    hipdnnCacheStoreMergeResolveFn_t resolve,
                                    void* resolveContext)
{
    if(!validAddress(address) || resolve == nullptr)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    auto& inst = *static_cast<StoreInstance*>(userData);
    ++inst.bucket->calls;
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    bool aborted = false;
    const auto status = inst.bucket->store.merge(
        toAddress(*address),
        [&](const std::optional<std::vector<uint8_t>>& existing)
            -> std::optional<std::vector<uint8_t>> {
            const bool hasExisting = existing.has_value();
            const void* existingData
                = (hasExisting && !existing->empty()) ? existing->data() : nullptr;
            const size_t existingSize = hasExisting ? existing->size() : 0U;
            const void* outData = nullptr;
            size_t outSize = 0;
            const auto resolveOnce = [&] {
                return resolve(resolveContext,
                               hasExisting ? 1 : 0,
                               existingData,
                               existingSize,
                               &outData,
                               &outSize);
            };
            int action = resolveOnce();
            if(inst.retryMerge && action > 0 && outSize > 0)
            {
                // A compare-and-swap retry may still refer to the first proposal, including
                // when the retried resolver decides to keep the existing value instead.
                const auto* first = static_cast<const uint8_t*>(outData);
                const std::vector<uint8_t> saved(first, first + outSize);
                action = resolveOnce();
                if(!std::equal(saved.begin(), saved.end(), first))
                {
                    aborted = true;
                    return std::nullopt;
                }
            }
            if(action < 0)
            {
                aborted = true;
                return std::nullopt;
            }
            if(action == 0)
            {
                return std::nullopt;
            }
            const auto* raw = static_cast<const uint8_t*>(outData);
            return (raw != nullptr && outSize > 0) ? std::vector<uint8_t>(raw, raw + outSize)
                                                   : std::vector<uint8_t>{};
        });
    if(aborted)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    return toPluginStatus(status);
}

void storeTouch(void* userData, const hipdnnCacheStoreAddress_t* address)
{
    if(!validAddress(address))
    {
        return;
    }
    const auto& inst = *static_cast<StoreInstance*>(userData);
    if(inst.readOnly)
    {
        return;
    }
    inst.bucket->store.touch(toAddress(*address));
}

hipdnnCacheStoreStatus_t storeEnumerate(void* userData,
                                        const char* nameSpace,
                                        size_t nameSpaceSize,
                                        hipdnnCacheStoreEnumerateFn_t sink,
                                        void* enumerateContext)
{
    if((nameSpace == nullptr && nameSpaceSize != 0U) || sink == nullptr)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    const auto& inst = *static_cast<StoreInstance*>(userData);
    std::vector<hipdnn_data_sdk::utilities::Sha256Digest> digests;
    const auto status
        = inst.bucket->store.enumerate(std::string_view(nameSpace, nameSpaceSize), digests);
    if(status != hipdnn_backend::cache::StoreStatus::OK)
    {
        return toPluginStatus(status);
    }
    for(const auto& d : digests)
    {
        if(sink(enumerateContext, d.data()) == 0)
        {
            return HIPDNN_CACHE_STORE_OK;
        }
    }
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storeUsage(void* userData, hipdnnCacheStoreUsage_t* out)
{
    if(out == nullptr || out->struct_size < HIPDNN_CACHE_STORE_USAGE_V1_SIZE)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    const size_t callerSize = out->struct_size;
    const auto& inst = *static_cast<StoreInstance*>(userData);
    HIPDNN_PLUGIN_LOG_INFO("querying fixture cache store usage: " << inst.description);
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    hipdnn_backend::cache::StoreUsage usage;
    const auto status = inst.bucket->store.usage(usage);
    if(status != hipdnn_backend::cache::StoreStatus::OK)
    {
        return toPluginStatus(status);
    }
    out->struct_size = inst.badUsageShort ? (HIPDNN_CACHE_STORE_USAGE_V1_SIZE - 1)
                                          : std::min(callerSize, sizeof(*out));
    out->rotating_bytes = usage.rotatingBytes;
    out->rotating_entries = usage.rotatingEntries;
    out->pinned_bytes = usage.pinnedBytes;
    out->pinned_entries = usage.pinnedEntries;
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storePrune(void* userData,
                                    const hipdnnCacheStorePruneTarget_t* target,
                                    hipdnnCacheStorePruneResult_t* result,
                                    hipdnnCacheStoreUsage_t* remaining)
{
    if(target == nullptr || target->struct_size < HIPDNN_CACHE_STORE_PRUNE_TARGET_V1_SIZE
       || result == nullptr || result->struct_size < HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE
       || (remaining != nullptr && remaining->struct_size < HIPDNN_CACHE_STORE_USAGE_V1_SIZE))
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    const size_t callerResultSize = result->struct_size;
    const size_t callerRemainingSize = remaining != nullptr ? remaining->struct_size : 0U;
    auto& inst = *static_cast<StoreInstance*>(userData);
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    hipdnn_backend::cache::PruneTarget coreTarget;
    coreTarget.maxBytes = target->max_bytes;
    coreTarget.maxEntries = target->max_entries;
    coreTarget.pinnedMaxBytes = target->pinned_max_bytes;
    coreTarget.pinnedMaxEntries = target->pinned_max_entries;
    hipdnn_backend::cache::PruneResult coreResult;
    const auto status = inst.bucket->store.prune(coreTarget, coreResult);
    if(status != hipdnn_backend::cache::StoreStatus::OK)
    {
        return toPluginStatus(status);
    }
    result->struct_size = inst.badPruneResultShort ? (HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE - 1)
                                                   : std::min(callerResultSize, sizeof(*result));
    result->removed_entries = coreResult.removedEntries;
    result->removed_bytes = coreResult.removedBytes;
    result->remaining_known = (remaining != nullptr && coreResult.remainingKnown) ? 1U : 0U;
    result->reserved = 0U;
    if(remaining != nullptr && coreResult.remainingKnown)
    {
        remaining->struct_size = inst.badPruneRemainingShort
                                     ? (HIPDNN_CACHE_STORE_USAGE_V1_SIZE - 1)
                                     : std::min(callerRemainingSize, sizeof(*remaining));
        remaining->rotating_bytes = coreResult.remaining.rotatingBytes;
        remaining->rotating_entries = coreResult.remaining.rotatingEntries;
        remaining->pinned_bytes = coreResult.remaining.pinnedBytes;
        remaining->pinned_entries = coreResult.remaining.pinnedEntries;
    }
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storeClear(void* userData)
{
    auto& inst = *static_cast<StoreInstance*>(userData);
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    return toPluginStatus(inst.bucket->store.clear());
}

const char* storeDescribe(void* userData)
{
    return static_cast<StoreInstance*>(userData)->description.c_str();
}

// Read-only minimal store (`testro://`): only get and release are populated, so user_data is a
// leaked bucket pointer that needs no destroy callback.
hipdnnCacheStoreStatus_t
    roGet(void* userData, const hipdnnCacheStoreAddress_t* address, hipdnnCacheStoreValue_t* out)
{
    if(!validAddress(address) || out == nullptr
       || out->struct_size < HIPDNN_CACHE_STORE_VALUE_V1_SIZE)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    const size_t callerSize = out->struct_size;
    auto& bucket = *static_cast<Bucket*>(userData);
    std::vector<uint8_t> bytes;
    const auto status = bucket.store.get(toAddress(*address), bytes);
    if(status != hipdnn_backend::cache::StoreStatus::OK)
    {
        return toPluginStatus(status);
    }
    auto* copy = new std::vector<uint8_t>(std::move(bytes));
    out->struct_size = std::min(callerSize, sizeof(*out));
    out->data = copy->empty() ? nullptr : copy->data();
    out->size = copy->size();
    out->release_context = copy;
    return HIPDNN_CACHE_STORE_OK;
}
} // namespace

extern "C" {

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetName(const char** name)
{
    if(name == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
#if defined(CACHE_STORE_FIXTURE_DUPLICATE)
    *name = "test_cache_store_duplicate_plugin";
#else
    *name = "test_cache_store_plugin";
#endif
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetVersion(const char** version)
{
    if(version == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *version = "1.0.0";
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetApiVersion(const char** version)
{
    if(version == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *version = HIPDNN_CACHE_API_VERSION;
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginGetType(hipdnnPluginType_t* type)
{
    if(type == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    *type = HIPDNN_PLUGIN_TYPE_CACHE;
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT void hipdnnPluginGetLastErrorString(const char** errorStr)
{
    if(errorStr != nullptr)
    {
        *errorStr = tLastError.c_str();
    }
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLoggingCallback(hipdnnCallback_t cb)
{
    if(cb == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    hipdnn_plugin_sdk::logging::initializeCallbackLogging("cacheStoreFixture", cb);
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLogLevel(hipdnnSeverity_t level)
{
    hipdnn_plugin_sdk::logging::setLogLevel(level);
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginGetSchemes(const char** schemes)
{
    if(schemes == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
#if defined(CACHE_STORE_FIXTURE_DUPLICATE)
    *schemes = "file;testmem;testunique";
#else
    *schemes = "file;testmem;testmem-alias;testro;testnodesc";
#endif
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginOpen(
    const hipdnnCachePluginOpenOptions_t* options, hipdnnCacheStoreTable_t* table)
{
    if(options == nullptr || options->struct_size < HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE
       || options->url == nullptr || options->reserved != 0U || table == nullptr
       || table->struct_size < HIPDNN_CACHE_STORE_TABLE_V1_SIZE)
    {
        tLastError = "invalid open options or undersized table";
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    if((options->flags & ~HIPDNN_CACHE_PLUGIN_OPEN_V1_KNOWN_FLAGS) != 0U)
    {
        tLastError = "unknown cache plugin open flags";
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    const bool writable = (options->flags & HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE) != 0U;
    const std::string_view urlView(options->url);
    if(hasQueryFlag(urlView, "open_fail=1"))
    {
        // Simulate an upstream error that contains both private details and the raw URL.
        tLastError = "fixture-private-detail: " + std::string(urlView);
        return HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
    }

    const auto scheme = parseScheme(urlView);
    const auto bucketKey = parseBucketKey(urlView);
    HIPDNN_PLUGIN_LOG_INFO("opening fixture cache store: " << scheme << "://" << bucketKey);
    auto bucket = BucketRegistry::get(bucketKey);

    const size_t callerTableSize = table->struct_size;
    std::memset(table, 0, HIPDNN_CACHE_STORE_TABLE_V1_SIZE);
    table->struct_size = std::min(callerTableSize, sizeof(*table));
    table->version = HIPDNN_CACHE_STORE_TABLE_VERSION;

    if(scheme == "testro")
    {
        table->user_data = bucket.get();
        table->capabilities
            = HIPDNN_CACHE_STORE_CAP_PERSISTENT | HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE;
        table->get = &roGet;
        table->release = &storeRelease;
        return HIPDNN_PLUGIN_STATUS_SUCCESS;
    }

    auto instance = std::make_unique<StoreInstance>();
    instance->bucket = std::move(bucket);
    instance->readOnly = !writable;
    instance->flipReadOnlyOnWrite = hasQueryFlag(urlView, "flip_readonly=1");
    instance->forceTimeout = hasQueryFlag(urlView, "timeout=1");
    instance->retryMerge = hasQueryFlag(urlView, "retry_merge=1");
    instance->abortOnDestroy = hasQueryFlag(urlView, "crash_on_destroy=1");
    instance->badUsageShort = hasQueryFlag(urlView, "bad_usage=short");
    instance->badValueShort = hasQueryFlag(urlView, "bad_value=short");
    instance->badPruneResultShort = hasQueryFlag(urlView, "bad_prune_result=short");
    instance->badPruneRemainingShort = hasQueryFlag(urlView, "bad_prune_remaining=short");
#if defined(CACHE_STORE_FIXTURE_DUPLICATE)
    instance->description = "duplicate fixture store " + bucketKey;
#else
    instance->description = "testmem store " + bucketKey;
#endif

    uint32_t caps = HIPDNN_CACHE_STORE_CAP_PERSISTENT | HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE
                    | HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE | HIPDNN_CACHE_STORE_CAP_ENUMERABLE
                    | HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE;
    if(writable)
    {
        caps |= HIPDNN_CACHE_STORE_CAP_WRITABLE;
    }

    table->user_data = BucketRegistry::track(std::move(instance));
    table->capabilities = caps;
    table->get = &storeGet;
    table->release = &storeRelease;
    table->put = &storePut;
    table->remove = &storeRemove;
    table->destroy = &storeDestroy;
    table->merge = &storeMerge;
    table->touch = &storeTouch;
    table->enumerate = &storeEnumerate;
    table->usage = &storeUsage;
    table->prune = &storePrune;
    table->clear = &storeClear;
    table->describe = (scheme == "testnodesc") ? nullptr : &storeDescribe;
    if(hasQueryFlag(urlView, "bad_table=version0"))
    {
        table->version = 0U;
        // On version 0, the backend must NOT invoke destroy; untrack here so LSAN is clean.
        BucketRegistry::untrack(static_cast<StoreInstance*>(table->user_data));
        table->user_data = nullptr;
    }
    else if(hasQueryFlag(urlView, "bad_table=short"))
    {
        table->struct_size = HIPDNN_CACHE_STORE_TABLE_V1_SIZE - 1;
    }
    else if(hasQueryFlag(urlView, "bad_table=null_get"))
    {
        table->get = nullptr;
    }
    else if(hasQueryFlag(urlView, "bad_table=null_release"))
    {
        table->release = nullptr;
    }
    else if(hasQueryFlag(urlView, "bad_table=null_usage"))
    {
        table->usage = nullptr;
    }
    else if(hasQueryFlag(urlView, "bad_table=null_prune"))
    {
        table->prune = nullptr;
    }
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

} // extern "C"
