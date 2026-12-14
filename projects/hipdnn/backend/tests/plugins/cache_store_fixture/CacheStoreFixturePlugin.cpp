// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_plugin_sdk/CachePluginApi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{

using Digest = std::array<uint8_t, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES>;

thread_local std::string tLastError;

struct Entry
{
    std::vector<uint8_t> bytes;
    bool pinned = false;
    uint64_t lastUse = 0;
};

struct Bucket
{
    std::mutex mutex;
    uint64_t clock = 0;
    std::map<std::pair<std::string, Digest>, Entry> entries;
    std::atomic<int> calls{0};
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

std::string lowerAscii(std::string_view in)
{
    std::string out(in);
    for(char& c : out)
    {
        if(c >= 'A' && c <= 'Z')
        {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

std::string parseScheme(std::string_view url)
{
    const auto sep = url.find("://");
    return sep == std::string_view::npos ? std::string{} : lowerAscii(url.substr(0, sep));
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

std::pair<std::string, Digest> makeKey(const hipdnnCacheStoreAddress_t& addr)
{
    Digest d{};
    std::memcpy(d.data(), addr.digest, HIPDNN_CACHE_PLUGIN_DIGEST_BYTES);
    std::string ns(addr.name_space, addr.name_space_size);
    return {std::move(ns), d};
}

hipdnnCacheStoreUsage_t computeUsageLocked(const Bucket& bucket)
{
    hipdnnCacheStoreUsage_t u{};
    for(const auto& [key, entry] : bucket.entries)
    {
        (void)key;
        if(entry.pinned)
        {
            u.pinned_entries += 1;
            u.pinned_bytes += entry.bytes.size();
        }
        else
        {
            u.rotating_entries += 1;
            u.rotating_bytes += entry.bytes.size();
        }
    }
    return u;
}

struct StoreInstance
{
    std::shared_ptr<Bucket> bucket;
    std::string description;
    bool readOnly = false;
    bool flipReadOnlyOnWrite = false;
    bool forceTimeout = false;
    bool abortOnDestroy = false;
};

hipdnnCacheStoreStatus_t
    storeGet(void* userData, const hipdnnCacheStoreAddress_t* address, hipdnnCacheStoreValue_t* out)
{
    const auto& inst = *static_cast<StoreInstance*>(userData);
    ++inst.bucket->calls;
    if(inst.forceTimeout)
    {
        return HIPDNN_CACHE_STORE_TIMEOUT;
    }
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    const auto found = inst.bucket->entries.find(makeKey(*address));
    if(found == inst.bucket->entries.end())
    {
        return HIPDNN_CACHE_STORE_MISS;
    }
    if(!inst.readOnly)
    {
        found->second.lastUse = ++inst.bucket->clock;
    }
    auto* copy = new std::vector<uint8_t>(found->second.bytes);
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
    const auto* raw = static_cast<const uint8_t*>(data);
    std::vector<uint8_t> bytes = (raw != nullptr && size > 0)
                                     ? std::vector<uint8_t>(raw, raw + size)
                                     : std::vector<uint8_t>{};
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    const auto key = makeKey(*address);
    if(mode == HIPDNN_CACHE_STORE_PUT_IF_ABSENT && inst.bucket->entries.count(key) != 0)
    {
        return HIPDNN_CACHE_STORE_EXISTS;
    }
    auto& slot = inst.bucket->entries[key];
    slot.bytes = std::move(bytes);
    slot.pinned = address->pinned != 0;
    slot.lastUse = ++inst.bucket->clock;
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storeRemove(void* userData, const hipdnnCacheStoreAddress_t* address)
{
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
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    return inst.bucket->entries.erase(makeKey(*address)) > 0 ? HIPDNN_CACHE_STORE_OK
                                                             : HIPDNN_CACHE_STORE_MISS;
}

void storeDestroy(void* userData)
{
    auto* inst = static_cast<StoreInstance*>(userData);
    if(inst->abortOnDestroy)
    {
        std::abort();
    }
    BucketRegistry::untrack(inst);
}

hipdnnCacheStoreStatus_t storeMerge(void* userData,
                                    const hipdnnCacheStoreAddress_t* address,
                                    hipdnnCacheStoreMergeResolveFn_t resolve,
                                    void* resolveContext)
{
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
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    const auto key = makeKey(*address);
    const auto found = inst.bucket->entries.find(key);
    const bool hasExisting = found != inst.bucket->entries.end();
    const void* existingData
        = (hasExisting && !found->second.bytes.empty()) ? found->second.bytes.data() : nullptr;
    const size_t existingSize = hasExisting ? found->second.bytes.size() : 0U;

    const void* outData = nullptr;
    size_t outSize = 0;
    const int action = resolve(
        resolveContext, hasExisting ? 1 : 0, existingData, existingSize, &outData, &outSize);
    if(action < 0)
    {
        return HIPDNN_CACHE_STORE_FAILED;
    }
    if(action == 0)
    {
        return HIPDNN_CACHE_STORE_OK;
    }
    const auto* raw = static_cast<const uint8_t*>(outData);
    auto& slot = inst.bucket->entries[key];
    slot.bytes = (raw != nullptr && outSize > 0) ? std::vector<uint8_t>(raw, raw + outSize)
                                                 : std::vector<uint8_t>{};
    slot.pinned = address->pinned != 0;
    slot.lastUse = ++inst.bucket->clock;
    return HIPDNN_CACHE_STORE_OK;
}

void storeTouch(void* userData, const hipdnnCacheStoreAddress_t* address)
{
    const auto& inst = *static_cast<StoreInstance*>(userData);
    if(inst.readOnly)
    {
        return;
    }
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    const auto found = inst.bucket->entries.find(makeKey(*address));
    if(found != inst.bucket->entries.end())
    {
        found->second.lastUse = ++inst.bucket->clock;
    }
}

hipdnnCacheStoreStatus_t storeEnumerate(void* userData,
                                        const char* nameSpace,
                                        size_t nameSpaceSize,
                                        hipdnnCacheStoreEnumerateFn_t sink,
                                        void* enumerateContext)
{
    const auto& inst = *static_cast<StoreInstance*>(userData);
    const std::string target(nameSpace, nameSpaceSize);
    std::vector<Digest> digests;
    {
        const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
        for(const auto& [key, entry] : inst.bucket->entries)
        {
            (void)entry;
            if(key.first == target)
            {
                digests.push_back(key.second);
            }
        }
    }
    for(const auto& d : digests)
    {
        if(sink(enumerateContext, d.data()) == 0)
        {
            return HIPDNN_CACHE_STORE_FAILED;
        }
    }
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storeUsage(void* userData, hipdnnCacheStoreUsage_t* out)
{
    const auto& inst = *static_cast<StoreInstance*>(userData);
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    *out = computeUsageLocked(*inst.bucket);
    return HIPDNN_CACHE_STORE_OK;
}

hipdnnCacheStoreStatus_t storePrune(void* userData,
                                    const hipdnnCacheStorePruneTarget_t* target,
                                    hipdnnCacheStorePruneResult_t* result)
{
    auto& inst = *static_cast<StoreInstance*>(userData);
    if(inst.readOnly || inst.flipReadOnlyOnWrite)
    {
        inst.readOnly = true;
        return HIPDNN_CACHE_STORE_READ_ONLY;
    }
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    auto usage = computeUsageLocked(*inst.bucket);

    struct Candidate
    {
        std::pair<std::string, Digest> key;
        uint64_t lastUse = 0;
        size_t bytes = 0;
        bool pinned = false;
    };
    std::vector<Candidate> rotating;
    std::vector<Candidate> pinned;
    for(const auto& [key, entry] : inst.bucket->entries)
    {
        auto& list = entry.pinned ? pinned : rotating;
        list.push_back({key, entry.lastUse, entry.bytes.size(), entry.pinned});
    }
    const auto byOldest
        = [](const Candidate& a, const Candidate& b) { return a.lastUse < b.lastUse; };
    std::sort(rotating.begin(), rotating.end(), byOldest);
    std::sort(pinned.begin(), pinned.end(), byOldest);

    const auto overTotal = [&] {
        return (usage.rotating_bytes + usage.pinned_bytes) > target->max_bytes
               || (usage.rotating_entries + usage.pinned_entries) > target->max_entries;
    };
    const auto overPinned = [&] {
        return usage.pinned_bytes > target->pinned_max_bytes
               || usage.pinned_entries > target->pinned_max_entries;
    };

    uint64_t removedEntries = 0;
    uint64_t removedBytes = 0;
    for(const auto& c : rotating)
    {
        if(!overTotal())
        {
            break;
        }
        inst.bucket->entries.erase(c.key);
        usage.rotating_entries -= 1;
        usage.rotating_bytes -= c.bytes;
        removedEntries += 1;
        removedBytes += c.bytes;
    }
    for(const auto& c : pinned)
    {
        if(!overTotal() || !overPinned())
        {
            break;
        }
        inst.bucket->entries.erase(c.key);
        usage.pinned_entries -= 1;
        usage.pinned_bytes -= c.bytes;
        removedEntries += 1;
        removedBytes += c.bytes;
    }

    result->removed_entries = removedEntries;
    result->removed_bytes = removedBytes;
    result->remaining = usage;
    result->remaining_known = 1U;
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
    const std::lock_guard<std::mutex> lock(inst.bucket->mutex);
    inst.bucket->entries.clear();
    return HIPDNN_CACHE_STORE_OK;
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
    auto& bucket = *static_cast<Bucket*>(userData);
    const std::lock_guard<std::mutex> lock(bucket.mutex);
    const auto found = bucket.entries.find(makeKey(*address));
    if(found == bucket.entries.end())
    {
        return HIPDNN_CACHE_STORE_MISS;
    }
    auto* copy = new std::vector<uint8_t>(found->second.bytes);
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
    *version = "1.2.0";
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

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLoggingCallback(hipdnnCallback_t /*cb*/)
{
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnPluginSetLogLevel(hipdnnSeverity_t /*level*/)
{
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginGetSchemes(const char** schemes)
{
    if(schemes == nullptr)
    {
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
#if defined(CACHE_STORE_FIXTURE_DUPLICATE)
    *schemes = "testmem;testunique";
#else
    *schemes = "testmem;testmem-alias;testro;testnodesc";
#endif
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginOpen(const char* url,
                                                                int writable,
                                                                hipdnnCacheStoreTable_t* table)
{
    if(url == nullptr || table == nullptr || table->struct_size < sizeof(hipdnnCacheStoreTable_t))
    {
        tLastError = "invalid url or undersized table";
        return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    }
    const std::string_view urlView(url);
    if(hasQueryFlag(urlView, "open_fail=1"))
    {
        tLastError = "simulated open failure";
        return HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
    }

    const auto scheme = parseScheme(urlView);
    const auto bucketKey = parseBucketKey(urlView);
    auto bucket = BucketRegistry::get(bucketKey);

    std::memset(table, 0, sizeof(*table));
    table->struct_size = sizeof(*table);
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
    instance->readOnly = (writable == 0);
    instance->flipReadOnlyOnWrite = hasQueryFlag(urlView, "flip_readonly=1");
    instance->forceTimeout = hasQueryFlag(urlView, "timeout=1");
    instance->abortOnDestroy = hasQueryFlag(urlView, "crash_on_destroy=1");
#if defined(CACHE_STORE_FIXTURE_DUPLICATE)
    instance->description = "duplicate fixture store " + bucketKey;
#else
    instance->description = "testmem store " + bucketKey;
#endif

    uint32_t caps = HIPDNN_CACHE_STORE_CAP_PERSISTENT | HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE
                    | HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE | HIPDNN_CACHE_STORE_CAP_ENUMERABLE
                    | HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE;
    if(writable != 0)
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
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

} // extern "C"
