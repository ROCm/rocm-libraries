// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/UnifiedCache.hpp"

#include "cache/CacheStorePluginManager.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/StoreMerge.hpp"
#include "cache/UnifiedCacheState.hpp"
#include "logging/Logging.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <algorithm>
#include <system_error>
#include <utility>

namespace hipdnn_backend::cache
{

using hipdnn_data_sdk::utilities::Sha256Digest;
using hipdnn_data_sdk::utilities::toHex;
using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_PINNED;
using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_REPLACEABLE;
using hipdnn_data_sdk::utilities::cache::cacheEntryDigest;
using hipdnn_data_sdk::utilities::cache::CacheKeyBuilder;
using hipdnn_data_sdk::utilities::cache::ConstBytes;
using hipdnn_data_sdk::utilities::cache::frameCacheEntry;
using hipdnn_data_sdk::utilities::cache::FrameCheck;
using hipdnn_data_sdk::utilities::cache::isCorruptFrameCheck;
using hipdnn_data_sdk::utilities::cache::readFramedCacheEntry;

/// One in-process production of a value, which concurrent callers wait for (§8.5).
struct UnifiedCache::InFlight
{
    std::mutex mutex;
    std::condition_variable done;
    bool finished = false;
    std::shared_ptr<const std::vector<uint8_t>> result;
};

namespace
{

/// Writes between prune attempts after a prune failed or timed out.
constexpr uint64_t PRUNE_BACKOFF_WRITES = 256;
/// Pruning brings usage to this percent of each cap, so the next writes do not prune again.
constexpr uint64_t PRUNE_LOW_WATER_PERCENT = 90;
/// How often free space under L1 is checked.
constexpr auto SPACE_CHECK_INTERVAL = std::chrono::seconds(30);
/// What an L0 entry costs beyond its value and its key, which is held twice (the map and the
/// recency list): the nodes, the value's control block and the bookkeeping fields.
constexpr uint64_t L0_ENTRY_OVERHEAD_BYTES = 256;

static_assert(CacheLimitDefaults::L1_TOUCH_INTERVAL == FileCacheStore::TOUCH_INTERVAL,
              "the core refreshes L1 recency at the granularity the file store keeps it");

/// @p percent of @p value without overflow, and without rounding small values down to zero
/// more than integer arithmetic must.
uint64_t percentOf(uint64_t value, uint64_t percent)
{
    return value / 100 * percent + value % 100 * percent / 100;
}

/// UTF-8 text of a path. `path::string()` converts through the ANSI code page on Windows and
/// throws for characters it cannot map.
std::string pathText(const std::filesystem::path& path)
{
    return path.u8string();
}

/// The key consumers passed, or the salted one when a salt applies.
ConstBytes effectiveKey(const std::vector<uint8_t>& saltedKey, ConstBytes key)
{
    return saltedKey.empty() ? key : ConstBytes(saltedKey);
}

uint16_t flagsFor(const NamespaceSpec& spec)
{
    uint16_t flags = 0;
    if(spec.pinned)
    {
        flags = static_cast<uint16_t>(flags | CACHE_ENTRY_PINNED);
    }
    if(spec.replaceable)
    {
        flags = static_cast<uint16_t>(flags | CACHE_ENTRY_REPLACEABLE);
    }
    return flags;
}

std::shared_ptr<const std::vector<uint8_t>> copyBytes(ConstBytes bytes)
{
    return std::make_shared<const std::vector<uint8_t>>(bytes.data, bytes.data + bytes.size);
}

/// Whether a record that verified may be used (§7.4). A throwing validator rejects the record.
bool recordValid(const NamespaceSpec& spec, ConstBytes value)
{
    if(!spec.isValid)
    {
        return true;
    }
    try
    {
        return spec.isValid(value);
    }
    catch(...)
    {
        return false;
    }
}

CacheAddress addressFor(const NamespaceSpec& spec, ConstBytes key)
{
    CacheAddress address;
    address.nameSpace = spec.name;
    address.digest = cacheEntryDigest(spec.name, spec.schemaVersion, key);
    address.pinned = spec.pinned;
    return address;
}

/// Runs a consumer-supplied producer; any exception is a failed production (§12).
std::optional<std::vector<uint8_t>> runProducer(const ValueProducer& producer)
{
    try
    {
        return producer();
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::shared_ptr<const std::vector<uint8_t>> share(std::optional<std::vector<uint8_t>> value)
{
    if(!value)
    {
        return nullptr;
    }
    return std::make_shared<const std::vector<uint8_t>>(std::move(*value));
}

const char* statusName(StoreStatus status)
{
    switch(status)
    {
    case StoreStatus::OK:
        return "ok";
    case StoreStatus::MISS:
        return "miss";
    case StoreStatus::EXISTS:
        return "exists";
    case StoreStatus::READ_ONLY:
        return "read-only";
    case StoreStatus::UNSUPPORTED:
        return "unsupported";
    case StoreStatus::TIMEOUT:
        return "timed out";
    case StoreStatus::FAILED:
        return "failed";
    default:
        return "unknown";
    }
}

const char* frameCheckName(FrameCheck check)
{
    switch(check)
    {
    case FrameCheck::OK:
        return "ok";
    case FrameCheck::TRUNCATED:
        return "truncated";
    case FrameCheck::BAD_MAGIC:
        return "not a cache entry";
    case FrameCheck::UNSUPPORTED_FORMAT:
        return "unsupported format";
    case FrameCheck::UNSUPPORTED_FLAGS:
        return "unsupported flags";
    case FrameCheck::BAD_CHECKSUM:
        return "checksum mismatch";
    case FrameCheck::NAMESPACE_MISMATCH:
        return "namespace mismatch";
    case FrameCheck::SCHEMA_MISMATCH:
        return "schema mismatch";
    case FrameCheck::KEY_MISMATCH:
        return "key mismatch";
    default:
        return "unknown";
    }
}

Placement defaultPlacement(const CacheConfig& config)
{
    if(config.persistenceDisabled)
    {
        Placement none;
        none.summary = "persistence disabled by HIPDNN_DISABLE_CACHE";
        return none;
    }
    if(!config.storeUrl.empty())
    {
        // A networked store has no directory to place, relocate or create.
        Placement networked;
        networked.storeUrl = config.storeUrl;
        networked.l1Kind = FilesystemKind::SHARED;
        networked.summary = "L1 is the networked store " + redactStoreUrl(config.storeUrl);
        return networked;
    }
    if(config.root.empty())
    {
        Placement none;
        none.summary = "no cache root could be resolved";
        return none;
    }
    return resolvePlacement(placementInputsFromEnvironment(config.root, config.explicitRoot));
}

std::unique_ptr<ICacheStore> networkedStore(const std::string& url)
{
    if(auto store = CacheStorePluginManager::defaultInstance().open(url, true))
    {
        return store;
    }
    HIPDNN_BACKEND_LOG_WARN("unified cache: no store plugin for {}; caching in process memory only",
                            redactStoreUrl(url));
    return nullptr;
}

std::unique_ptr<ICacheStore> defaultStore(const Placement& placement)
{
    if(!placement.storeUrl.empty())
    {
        return networkedStore(placement.storeUrl);
    }
    FileStoreOptions options;
    options.root = *placement.l1Root;
    options.nodeLocal = placement.l1Kind != FilesystemKind::SHARED;
    return std::make_unique<FileCacheStore>(std::move(options));
}

DirectoryState
    defaultPrepareRoot(const std::filesystem::path& root, bool allowSymlink, bool relocated)
{
    // The relocated root lives under a shared temp directory, where another user could have
    // created it first; it is used only if this user owns it privately (§9.2).
    return relocated ? createRelocatedDirectory(root) : createCacheDirectory(root, allowSymlink);
}

} // namespace

namespace detail
{

MergeOutcome mergeIntoStore(ICacheStore& store,
                            const CacheAddress& address,
                            const NamespaceSpec& spec,
                            ConstBytes key,
                            ConstBytes value,
                            const RecordMergeRule& rule,
                            uint64_t limit)
{
    const auto flags = flagsFor(spec);
    MergeOutcome outcome;
    const MergeResolver resolver = [&](const std::optional<std::vector<uint8_t>>& existingFrame)
        -> std::optional<std::vector<uint8_t>> {
        std::optional<ConstBytes> existingValue;
        if(existingFrame)
        {
            const auto existingEntry
                = readFramedCacheEntry(*existingFrame, spec.name, spec.schemaVersion, key);
            if(existingEntry.check == FrameCheck::OK)
            {
                existingValue = existingEntry.value;
            }
            else if(!isCorruptFrameCheck(existingEntry.check))
            {
                outcome.keptUnreadableExisting = true;
                outcome.replaced = false;
                return std::nullopt;
            }
        }
        auto merged = rule(existingValue, value);
        if(!merged || merged->size() > limit)
        {
            // Keep the existing record; an oversized result is not stored anywhere (§8.7).
            outcome.oversized = merged.has_value();
            outcome.finalValue = existingValue ? copyBytes(*existingValue) : nullptr;
            outcome.replaced = false;
            return std::nullopt;
        }
        auto framed = frameCacheEntry(spec.name, spec.schemaVersion, flags, key, *merged);
        if(!framed)
        {
            outcome.framingFailed = true;
            return std::nullopt;
        }
        outcome.finalValue = share(std::move(merged));
        outcome.replaced = true;
        outcome.framedBytes = framed->size();
        return framed;
    };

    outcome.status = store.merge(address, resolver);
    if(outcome.status == StoreStatus::UNSUPPORTED)
    {
        std::vector<uint8_t> existing;
        const auto read = store.get(address, existing);
        if(read == StoreStatus::OK || read == StoreStatus::MISS)
        {
            std::optional<std::vector<uint8_t>> existingFrame;
            if(read == StoreStatus::OK)
            {
                existingFrame = std::move(existing);
            }
            auto toStore = resolver(existingFrame);
            outcome.status
                = toStore ? store.put(address, *toStore, PutMode::REPLACE) : StoreStatus::OK;
        }
        else
        {
            outcome.status = read;
            outcome.replaced = false;
        }
    }
    return outcome;
}

} // namespace detail

using detail::mergeIntoStore;

std::unique_ptr<ICacheStore> openSharedSource(const std::string& url, bool writable)
{
    try
    {
        if(const auto root = fileSourcePath(url))
        {
            // Read-only for lookups, so no write hazard of shared storage applies to them (§9);
            // nothing is created until a read finds a file (C3). The runtime writer's target is
            // shared, so it never takes a node-local lock (C5).
            FileStoreOptions options;
            options.root = *root;
            options.nodeLocal = false;
            options.readOnly = !writable;
            // What the runtime writer writes is for other users of the source too (§8.6).
            options.groupReadable = writable;
            return std::make_unique<FileCacheStore>(std::move(options));
        }
        return CacheStorePluginManager::defaultInstance().open(url, writable);
    }
    catch(...)
    {
        return nullptr;
    }
}

const std::vector<NamespaceSpec>& coreNamespaces()
{
    static const std::vector<NamespaceSpec> specs{fileDigestSpec()};
    return specs;
}

const char* toString(L2Origin origin)
{
    switch(origin)
    {
    case L2Origin::ENVIRONMENT:
        return "HIPDNN_CACHE_L2";
    case L2Origin::RELOCATED_ROOT:
        return "relocated cache root";
    case L2Origin::SITE:
        return "site";
    case L2Origin::SHIPPED:
        return "shipped";
    default:
        return "unknown";
    }
}

UnifiedCache& UnifiedCache::instance()
{
    // Intentionally leaked: a static destructor would run at exit before plugins and other
    // static destructors that may still use the cache are torn down.
    static auto* s_cache = new UnifiedCache(
        resolveCacheConfig, defaultPlacement, defaultStore, defaultPrepareRoot, openSharedSource);
    return *s_cache;
}

UnifiedCache::UnifiedCache(ConfigSource configSource,
                           PlacementResolver placementResolver,
                           StoreFactory storeFactory,
                           RootPreparer rootPreparer,
                           SourceFactory sourceFactory,
                           CacheTuning tuning)
    : _configSource(std::move(configSource))
    , _placementResolver(std::move(placementResolver))
    , _storeFactory(std::move(storeFactory))
    , _rootPreparer(std::move(rootPreparer))
    , _sourceFactory(std::move(sourceFactory))
    , _tuning(std::move(tuning))
{
}

std::shared_ptr<UnifiedCache::StoreState> UnifiedCache::makeStoreState(const CacheConfig& config,
                                                                       const std::string& identity)
{
    // Placement reads the filesystem but creates nothing (C3).
    auto state = std::make_shared<StoreState>();
    state->identity = identity;
    state->config = config;
    state->placement = _placementResolver(config);
    state->codeAllowed = state->placement.codeAllowed;
    state->allowSymlink = config.explicitRoot && !state->placement.relocated;
    if(state->placement.l1Root || !state->placement.storeUrl.empty())
    {
        state->store = _storeFactory(state->placement);
    }
    applyLimits(*state, config);

    logOnce("placement|" + identity + "|" + state->placement.summary,
            "unified cache: " + state->placement.summary,
            false);
    for(const auto& warning : state->placement.warnings)
    {
        std::string what = "placement-warning|";
        what.append(identity).append("|").append(warning);
        logOnce(what, "unified cache: " + warning, true);
    }
    return state;
}

std::shared_ptr<UnifiedCache::StoreState> UnifiedCache::storeFor(const CacheConfig& config)
{
    std::string identity;
    if(!config.persistenceDisabled && !config.storeUrl.empty())
    {
        identity = "url|" + config.storeUrl;
    }
    else if(!config.persistenceDisabled && !config.root.empty())
    {
        identity = pathText(config.root) + (config.explicitRoot ? "|explicit" : "|default");
    }

    std::shared_ptr<StoreState> existing;
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _stores.find(identity);
        if(found != _stores.end())
        {
            existing = found->second;
        }
    }
    if(existing)
    {
        // Storage identity is the root; limits are policy and follow the environment on every
        // lookup (§11.2).
        applyLimits(*existing, config);
        return existing;
    }

    auto state = makeStoreState(config, identity);
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto [entry, inserted] = _stores.emplace(identity, std::move(state));
    return entry->second;
}

UnifiedCache::Context UnifiedCache::resolve(const NamespaceSpec& spec, ConstBytes key)
{
    Context context;
    context.config = _configSource();
    // A local-only namespace never reaches L2, and stays in memory when L1 itself is a shared
    // networked store (HIPDNN_CACHE_STORE_URL, §8.5).
    context.mode = context.config.modeFor(spec.name);
    if(spec.localOnly)
    {
        context.mode = std::min(context.mode,
                                context.config.storeUrl.empty() ? NamespaceMode::LOCAL
                                                                : NamespaceMode::MEMORY);
    }
    if(context.config.persistenceDisabled || spec.memoryOnly)
    {
        context.mode = std::min(context.mode, NamespaceMode::MEMORY);
    }
    context.store = storeFor(context.config);
    if(!context.config.salt.empty())
    {
        context.saltedKey = CacheKeyBuilder("hipdnn.salted_key.v1")
                                .addString(context.config.salt)
                                .addBytes(key)
                                .take();
    }
    context.key = key;

    const auto effective = effectiveKey(context.saltedKey, key);
    context.l0Key.reserve(context.store->identity.size() + spec.name.size() + effective.size + 16);
    context.l0Key.append(context.store->identity);
    context.l0Key.push_back('\x1f');
    context.l0Key.append(spec.name);
    context.l0Key.push_back('\x1f');
    context.l0Key.append(std::to_string(spec.schemaVersion));
    context.l0Key.push_back('\x1f');
    context.l0Key.append(reinterpret_cast<const char*>(effective.data), effective.size);
    return context;
}

bool UnifiedCache::l1Usable(const Context& context, const NamespaceSpec& spec)
{
    const auto& state = *context.store;
    if(state.store == nullptr || context.mode == NamespaceMode::OFF
       || context.mode == NamespaceMode::MEMORY)
    {
        return false;
    }
    const std::lock_guard<std::mutex> lock(context.store->mutex);
    return !state.unusable && (!spec.code || state.codeAllowed);
}

uint64_t UnifiedCache::entryLimit(const NamespaceSpec& spec)
{
    if(spec.maxEntryBytes != 0)
    {
        return spec.maxEntryBytes;
    }
    return spec.code ? CacheLimitDefaults::MAX_CODE_BYTES : CacheLimitDefaults::MAX_RECORD_BYTES;
}

void UnifiedCache::applyLimits(StoreState& state, const CacheConfig& config)
{
    const bool ram = state.placement.l1Kind == FilesystemKind::RAM;
    const auto maxBytes = config.maxBytes.value_or(ram ? CacheLimitDefaults::MAX_BYTES_RAM
                                                       : CacheLimitDefaults::MAX_BYTES);
    const auto maxEntries = config.maxEntries.value_or(CacheLimitDefaults::MAX_ENTRIES);
    const std::lock_guard<std::mutex> lock(state.mutex);
    if(maxBytes < state.maxBytes || maxEntries < state.maxEntries)
    {
        // A lowered cap takes effect at the next write, not after a back-off.
        state.pruneBackoff = 0;
    }
    state.maxBytes = maxBytes;
    state.maxEntries = maxEntries;
}

std::mutex& UnifiedCache::mergeLockFor(const std::string& l0Key)
{
    return _mergeLocks[std::hash<std::string>{}(l0Key) % MERGE_LOCK_STRIPES];
}

bool UnifiedCache::prepareForWrite(const std::shared_ptr<StoreState>& statePtr)
{
    auto& state = *statePtr;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(state.prepared || state.unusable)
        {
            return state.prepared;
        }
    }
    if(!state.placement.l1Root)
    {
        // A networked store has no directory to create.
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.prepared = true;
        return true;
    }

    // The root is created on the first write only (C3).
    const auto directory
        = _rootPreparer(*state.placement.l1Root, state.allowSymlink, state.placement.relocated);
    const bool usable = directory == DirectoryState::DIRECTORY;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.prepared = usable;
        state.unusable = !usable;
    }
    if(!usable)
    {
        logOnce("prepare|" + state.identity + "|" + pathText(*state.placement.l1Root),
                "unified cache: cannot use " + pathText(*state.placement.l1Root) + " ("
                    + toString(directory) + ")",
                true);
    }
    return usable;
}

bool UnifiedCache::writableNow(StoreState& state)
{
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(state.mutex);
    if(now >= state.nextSpaceCheck && state.placement.l1Root)
    {
        state.nextSpaceCheck = now + SPACE_CHECK_INTERVAL;
        lock.unlock();
        std::error_code failed;
        const auto space = std::filesystem::space(*state.placement.l1Root, failed);
        lock.lock();
        if(!failed && space.capacity > 0)
        {
            const bool below = space.available < percentOf(
                                   space.capacity, CacheLimitDefaults::FREE_SPACE_FLOOR_PERCENT);
            if(below && !state.belowFreeSpaceFloor)
            {
                lock.unlock();
                logOnce("free-space|" + state.identity,
                        "unified cache: less than "
                            + std::to_string(CacheLimitDefaults::FREE_SPACE_FLOOR_PERCENT)
                            + "% free space under " + pathText(*state.placement.l1Root)
                            + "; new entries stay in process memory until space recovers",
                        true);
                lock.lock();
            }
            state.belowFreeSpaceFloor = below;
        }
    }
    return !state.belowFreeSpaceFloor;
}

std::optional<CachedValue> UnifiedCache::l0Get(const std::string& l0Key, bool* l1TouchDue)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _l0.find(l0Key);
    if(found == _l0.end())
    {
        return std::nullopt;
    }
    _l0Order.splice(_l0Order.end(), _l0Order, found->second.position);
    auto& entry = found->second;
    if(l1TouchDue != nullptr && entry.inL1)
    {
        const auto now = _tuning.clock();
        *l1TouchDue = now - entry.lastL1Touch >= _tuning.l1TouchInterval;
        if(*l1TouchDue)
        {
            entry.lastL1Touch = now;
        }
    }
    return entry.value;
}

void UnifiedCache::l0Put(const std::string& l0Key, const CachedValue& value, bool inL1)
{
    // The key is held twice, in the map and in the recency list, and every entry has a fixed
    // overhead, so empty values (negative entries) count against the budget too.
    const auto valueBytes = static_cast<uint64_t>(value.bytes ? value.bytes->size() : 0);
    const auto cost
        = valueBytes + 2 * static_cast<uint64_t>(l0Key.size()) + L0_ENTRY_OVERHEAD_BYTES;
    const auto now = inL1 ? _tuning.clock() : std::chrono::steady_clock::time_point{};
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _l0.find(l0Key);
    if(found != _l0.end())
    {
        _l0Bytes -= found->second.cost;
        if(cost > _tuning.l0MaxBytes)
        {
            // Too large to keep, and the old value must not be served in its place.
            _l0Order.erase(found->second.position);
            _l0.erase(found);
            return;
        }
        found->second.value = value;
        found->second.cost = cost;
        found->second.inL1 = inL1;
        found->second.lastL1Touch = now;
        _l0Order.splice(_l0Order.end(), _l0Order, found->second.position);
    }
    else
    {
        if(cost > _tuning.l0MaxBytes)
        {
            return;
        }
        _l0Order.push_back(l0Key);
        _l0.emplace(l0Key, L0Entry{value, std::prev(_l0Order.end()), cost, inL1, now});
    }
    _l0Bytes += cost;
    while(
        (_l0Bytes > _tuning.l0MaxBytes || static_cast<uint64_t>(_l0.size()) > _tuning.l0MaxEntries)
        && !_l0Order.empty())
    {
        const auto oldest = _l0.find(_l0Order.front());
        _l0Bytes -= oldest->second.cost;
        _l0.erase(oldest);
        _l0Order.pop_front();
    }
}

void UnifiedCache::l0MarkInL1(const std::string& l0Key)
{
    const auto now = _tuning.clock();
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _l0.find(l0Key);
    if(found != _l0.end())
    {
        found->second.inL1 = true;
        found->second.lastL1Touch = now;
    }
}

void UnifiedCache::l0Erase(const std::string& l0Key)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _l0.find(l0Key);
    if(found != _l0.end())
    {
        _l0Bytes -= found->second.cost;
        _l0Order.erase(found->second.position);
        _l0.erase(found);
    }
}

std::optional<CachedValue> UnifiedCache::l1Get(const Context& context, const NamespaceSpec& spec)
{
    auto& state = *context.store;
    if(state.placement.relocated && state.placement.l1Root)
    {
        bool needsCheck = false;
        {
            const std::lock_guard<std::mutex> lock(state.mutex);
            if(state.unusable)
            {
                return std::nullopt;
            }
            needsCheck = !state.prepared;
        }
        if(needsCheck && _tuning.relocatedRootChecker)
        {
            const auto directory = _tuning.relocatedRootChecker(*state.placement.l1Root);
            if(directory == DirectoryState::MISSING)
            {
                return std::nullopt;
            }
            if(directory != DirectoryState::DIRECTORY)
            {
                {
                    const std::lock_guard<std::mutex> lock(state.mutex);
                    state.unusable = true;
                }
                logOnce("relocated-read|" + state.identity + "|"
                            + pathText(*state.placement.l1Root),
                        "unified cache: cannot read relocated directory "
                            + pathText(*state.placement.l1Root) + " (" + toString(directory) + ")",
                        true);
                return std::nullopt;
            }
            const std::lock_guard<std::mutex> lock(state.mutex);
            state.prepared = true;
        }
    }

    const auto key = effectiveKey(context.saltedKey, context.key);
    const auto address = addressFor(spec, key);

    std::vector<uint8_t> framed;
    const auto status = state.store->get(address, framed);
    if(status == StoreStatus::MISS)
    {
        return std::nullopt;
    }
    if(status != StoreStatus::OK)
    {
        logOnce("read|" + state.identity + "|" + statusName(status),
                "unified cache: reading " + state.store->describe() + " " + statusName(status)
                    + "; treating as a miss",
                true);
        return std::nullopt;
    }

    const auto entry = readFramedCacheEntry(framed, spec.name, spec.schemaVersion, key);
    if(entry.check != FrameCheck::OK)
    {
        if(!isCorruptFrameCheck(entry.check))
        {
            // Intact entry from a newer format or flag version: keep it in place (§8.2).
            logOnce("unsupported-entry|" + state.identity + "|" + frameCheckName(entry.check),
                    "unified cache: an entry in " + state.store->describe() + " in " + spec.name
                        + " uses " + frameCheckName(entry.check)
                        + "; treating as a miss and keeping it",
                    false);
            return std::nullopt;
        }
        count(spec.name, &CacheCounters::badEntries);
        logOnce("bad-entry|" + state.identity + "|" + frameCheckName(entry.check),
                "unified cache: an entry in " + state.store->describe() + " in " + spec.name
                    + " was refused (" + frameCheckName(entry.check) + "); removing it",
                true);
        // The next write replaces it (§8.2).
        if(state.store->capabilities().writable)
        {
            state.store->remove(address);
        }
        return std::nullopt;
    }

    if(!recordValid(spec, entry.value))
    {
        // An invalid record is a miss at this tier; the next tier may hold a valid one (§7.4).
        return std::nullopt;
    }

    state.store->touch(address);
    markUsed(spec.name, address.digest);
    return CachedValue{copyBytes(entry.value), entry.flags};
}

namespace
{

/// Why @p store cannot be an L2 source, or with @p writer the runtime writer's target; empty if
/// it can.
std::string sourceRefusal(const ICacheStore* store, bool writer)
{
    if(store == nullptr)
    {
        return "no store for this URL in this build";
    }
    const auto capabilities = store->capabilities();
    if(!capabilities.sharedReadSafe)
    {
        // Every L2 store must be safe to read while other nodes write it (§9.2).
        return "its store is not safe to read while other nodes write it";
    }
    if(!capabilities.persistent)
    {
        return "its store does not keep entries beyond the process";
    }
    if(writer && !capabilities.writable)
    {
        return "its store is read-only";
    }
    return {};
}

} // namespace

std::shared_ptr<UnifiedCache::SharedSource> UnifiedCache::sharedSource(const std::string& url,
                                                                       bool writer)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    auto& source = (writer ? _writers : _sources)[url];
    if(!source)
    {
        source = std::make_shared<SharedSource>();
        source->url = url;
    }
    return source;
}

std::vector<UnifiedCache::SourceSlot> UnifiedCache::sourcesFor(const CacheConfig& config,
                                                               const StoreState& state)
{
    std::vector<SourceSlot> slots;
    if(config.persistenceDisabled)
    {
        return slots;
    }
    const auto add = [&](const std::string& url, L2Origin origin, bool codeAllowed) {
        if(url.empty())
        {
            return;
        }
        for(const auto& slot : slots)
        {
            if(slot.source->url == url)
            {
                return;
            }
        }
        slots.push_back(SourceSlot{sharedSource(url, false), origin, codeAllowed});
    };

    // Lookup order (§11.2). HIPDNN_CACHE_L2 is empty under secure execution, and the relocated
    // root is derived from HOME there, so code namespaces skip it (§9.3).
    for(const auto& url : config.l2Sources)
    {
        add(url, L2Origin::ENVIRONMENT, true);
    }
    if(state.placement.relocatedFrom)
    {
        add("file://" + pathText(*state.placement.relocatedFrom),
            L2Origin::RELOCATED_ROOT,
            state.placement.codeAllowed);
    }
    if(config.l2Defaults)
    {
        for(const auto& url : config.l2SiteSources)
        {
            add(url, L2Origin::SITE, true);
        }
        const auto& shipped = (!config.l2ShippedSources.empty() || !config.resolveDefaultShipped)
                                  ? config.l2ShippedSources
                                  : defaultShippedL2Sources();
        for(const auto& url : shipped)
        {
            add(url, L2Origin::SHIPPED, true);
        }
    }
    return slots;
}

ICacheStore* UnifiedCache::openSource(SharedSource& source)
{
    std::string refusal;
    ICacheStore* opened = nullptr;
    {
        const std::lock_guard<std::mutex> lock(source.mutex);
        if(source.tried)
        {
            return source.store.get();
        }
        source.tried = true;
        std::unique_ptr<ICacheStore> store;
        try
        {
            store = _sourceFactory ? _sourceFactory(source.url, false) : nullptr;
        }
        catch(...)
        {
            store.reset();
        }
        refusal = sourceRefusal(store.get(), false);
        if(refusal.empty())
        {
            source.store = std::move(store);
            opened = source.store.get();
        }
        source.refusal = refusal;
    }
    if(opened == nullptr)
    {
        logOnce("l2-refused|" + source.url,
                "unified cache: not using L2 source " + redactStoreUrl(source.url) + ": " + refusal,
                true);
    }
    return opened;
}

ICacheStore* UnifiedCache::openWriter(SharedSource& source, bool allowSymlink, bool prepare)
{
    std::string problem;
    ICacheStore* writable = nullptr;
    {
        const std::lock_guard<std::mutex> lock(source.mutex);
        if(!source.tried)
        {
            source.tried = true;
            std::unique_ptr<ICacheStore> store;
            try
            {
                store = _sourceFactory ? _sourceFactory(source.url, true) : nullptr;
            }
            catch(...)
            {
                store.reset();
            }
            source.refusal = sourceRefusal(store.get(), true);
            if(source.refusal.empty())
            {
                source.store = std::move(store);
            }
            problem = source.refusal;
        }
        // A store that met EROFS or EACCES since reports itself read-only (C6).
        if(source.store != nullptr && !source.unusable && source.store->capabilities().writable)
        {
            const auto root = fileSourcePath(source.url);
            if(root && !source.prepared && prepare)
            {
                // The root is created on the first write only (C3), as for L1. The writer's
                // target is configured, never the relocated per-user root.
                const auto directory = _rootPreparer(*root, allowSymlink, false);
                source.prepared = directory == DirectoryState::DIRECTORY;
                source.unusable = !source.prepared;
                if(source.unusable)
                {
                    problem = std::string("cannot use its root (") + toString(directory) + ")";
                }
            }
            if(!source.unusable)
            {
                writable = source.store.get();
            }
        }
    }
    if(!problem.empty())
    {
        logOnce("l2-writer-refused|" + source.url,
                "unified cache: the runtime writer cannot write " + redactStoreUrl(source.url)
                    + ": " + problem,
                true);
    }
    return writable;
}

UnifiedCache::WriterTarget
    UnifiedCache::writerTarget(const CacheConfig& config, const StoreState& state, bool prepare)
{
    WriterTarget target;
    if(!config.l2WriterUnrecognized.empty())
    {
        logOnce("l2-writer-mode|" + config.l2WriterUnrecognized,
                "unified cache: HIPDNN_CACHE_L2_WRITER=" + config.l2WriterUnrecognized
                    + " is not off, this-process or all; this process does not write L2",
                true);
    }
    if(config.l2Writer == L2WriterMode::OFF || config.persistenceDisabled)
    {
        return target;
    }

    // The first writable source in HIPDNN_CACHE_L2, else the relocated root; never a site or
    // shipped source (§8.6, §11.2). Sources the user named may be symlinks.
    for(const auto& url : config.l2Sources)
    {
        if(auto* store = openWriter(*sharedSource(url, true), true, prepare))
        {
            target.store = store;
            target.url = url;
            break;
        }
    }
    if(target.store == nullptr && state.placement.relocatedFrom)
    {
        const auto url = "file://" + pathText(*state.placement.relocatedFrom);
        if(auto* store = openWriter(*sharedSource(url, true), config.explicitRoot, prepare))
        {
            target.store = store;
            target.url = url;
            // Derived from HOME under secure execution (§9.3).
            target.codeAllowed = state.placement.codeAllowed;
        }
    }
    if(target.store == nullptr)
    {
        target.refusal
            = "no writable source in HIPDNN_CACHE_L2 and no relocated cache root to write to";
    }
    else if(config.l2Writer == L2WriterMode::ALL
            && !(target.store->capabilities().sharedWriteSafe
                 && target.store->capabilities().atomicMerge))
    {
        target.refusal = "HIPDNN_CACHE_L2_WRITER=all needs a target that is shared_write_safe and "
                         "atomic_merge, and "
                         + redactStoreUrl(target.url) + " is not";
        target.store = nullptr;
    }
    if(!target.refusal.empty())
    {
        logOnce("l2-writer|" + target.refusal,
                "unified cache: runtime writer refused: " + target.refusal,
                true);
    }
    return target;
}

void UnifiedCache::l2Write(const Context& context,
                           const NamespaceSpec& spec,
                           ConstBytes value,
                           uint16_t flags,
                           const RecordMergeRule* rule)
{
    if(context.mode != NamespaceMode::FULL)
    {
        return;
    }
    const auto target = writerTarget(context.config, *context.store, true);
    if(target.store == nullptr || (spec.code && !target.codeAllowed))
    {
        return;
    }

    const auto key = effectiveKey(context.saltedKey, context.key);
    const auto address = addressFor(spec, key);
    auto status = StoreStatus::FAILED;
    bool stored = false;
    try
    {
        if(spec.replaceable && rule != nullptr && *rule)
        {
            const auto outcome
                = mergeIntoStore(*target.store, address, spec, key, value, *rule, entryLimit(spec));
            status = outcome.status;
            stored = outcome.replaced;
        }
        else
        {
            const auto framed = frameCacheEntry(spec.name, spec.schemaVersion, flags, key, value);
            if(!framed)
            {
                return;
            }
            const auto mode = spec.replaceable ? PutMode::REPLACE : PutMode::IF_ABSENT;
            status = target.store->put(address, *framed, mode);
            if(status == StoreStatus::UNSUPPORTED && mode == PutMode::IF_ABSENT)
            {
                // Without hard links a write-once entry is replaced: its bytes are equivalent.
                status = target.store->put(address, *framed, PutMode::REPLACE);
            }
            stored = status == StoreStatus::OK;
            if(status == StoreStatus::EXISTS)
            {
                status = StoreStatus::OK;
            }
        }
    }
    catch(...)
    {
        // A throwing merge rule is a failed write (§12).
        status = StoreStatus::FAILED;
        stored = false;
    }

    if(status != StoreStatus::OK)
    {
        count(spec.name, &CacheCounters::writeFailuresL2);
        logOnce("l2-write|" + target.url + "|" + statusName(status),
                "unified cache: the runtime writer's write to " + redactStoreUrl(target.url) + " "
                    + statusName(status) + "; L1 and process memory are unaffected",
                true);
        return;
    }
    if(stored)
    {
        count(spec.name, &CacheCounters::writesL2);
        trace(context.config, "write L2", spec, context);
    }
}

std::optional<CachedValue> UnifiedCache::l2Get(const Context& context, const NamespaceSpec& spec)
{
    const auto key = effectiveKey(context.saltedKey, context.key);
    const auto address = addressFor(spec, key);
    for(const auto& slot : sourcesFor(context.config, *context.store))
    {
        if(spec.code && !slot.codeAllowed)
        {
            continue;
        }
        auto* store = openSource(*slot.source);
        if(store == nullptr)
        {
            continue;
        }
        const auto& url = slot.source->url;

        std::vector<uint8_t> framed;
        const auto status = store->get(address, framed);
        if(status == StoreStatus::MISS)
        {
            continue;
        }
        if(status != StoreStatus::OK)
        {
            logOnce("l2-read|" + url + "|" + statusName(status),
                    "unified cache: reading L2 source " + redactStoreUrl(url) + " "
                        + statusName(status) + "; trying the next source",
                    true);
            continue;
        }

        const auto entry = readFramedCacheEntry(framed, spec.name, spec.schemaVersion, key);
        if(entry.check != FrameCheck::OK)
        {
            if(isCorruptFrameCheck(entry.check))
            {
                // L2 is read-only here, so the entry stays; whoever publishes the source replaces it.
                count(spec.name, &CacheCounters::badEntries);
                logOnce("l2-bad-entry|" + url + "|" + frameCheckName(entry.check),
                        "unified cache: an entry in L2 source " + redactStoreUrl(url) + " in "
                            + spec.name + " was refused (" + frameCheckName(entry.check) + ")",
                        true);
            }
            continue;
        }
        if(entry.value.size > entryLimit(spec))
        {
            count(spec.name, &CacheCounters::oversize);
            logOnce("l2-oversize|" + url + "|" + spec.name,
                    "unified cache: an entry in L2 source " + redactStoreUrl(url) + " in "
                        + spec.name + " is larger than the namespace's limit; skipped",
                    true);
            continue;
        }
        if(!recordValid(spec, entry.value))
        {
            continue;
        }
        markUsed(spec.name, address.digest);
        return CachedValue{copyBytes(entry.value), entry.flags};
    }
    return std::nullopt;
}

CachedValue UnifiedCache::promote(const Context& context,
                                  const NamespaceSpec& spec,
                                  const CachedValue& value,
                                  bool toL1)
{
    bool inL1 = false;
    if(toL1 && value.bytes)
    {
        if(spec.replaceable && spec.mergeRule)
        {
            // Through the merge rule, so a better record that another process wrote to L1 in
            // the meantime is kept, and served instead (§8.5).
            try
            {
                const std::lock_guard<std::mutex> mergeLock(mergeLockFor(context.l0Key));
                mergeLocked(context, spec, ConstBytes(*value.bytes), spec.mergeRule);
                if(auto stored = l0Get(context.l0Key))
                {
                    return *stored;
                }
            }
            catch(...)
            {
                // The copy failed; the hit is still served from process memory.
                l0Put(context.l0Key, value);
                return value;
            }
        }
        else
        {
            // Keep whatever another process put in L1 in the meantime.
            const auto written
                = l1Put(context, spec, ConstBytes(*value.bytes), value.flags, PutMode::IF_ABSENT);
            // L1 holds the entry now, so L0 hits keep it recent there (§8.7).
            inL1 = written == CacheWrite::STORED || written == CacheWrite::KEPT_EXISTING;
        }
    }
    l0Put(context.l0Key, value, inL1);
    return value;
}

std::optional<CachedValue>
    UnifiedCache::lookup(const Context& context, const NamespaceSpec& spec, bool countIt)
{
    bool touchL1 = false;
    if(auto value = l0Get(context.l0Key, &touchL1))
    {
        if(touchL1 && l1Usable(context, spec))
        {
            // An L0 hit is a use of the L1 entry too. Without a refresh, other processes would
            // see it as cold and evict it first; once per interval is enough (§8.7).
            context.store->store->touch(
                addressFor(spec, effectiveKey(context.saltedKey, context.key)));
        }
        if(countIt)
        {
            count(spec.name, &CacheCounters::hitsL0);
            trace(context.config, "hit L0", spec, context);
        }
        return value;
    }
    const bool l1 = l1Usable(context, spec);
    if(l1)
    {
        if(auto value = l1Get(context, spec))
        {
            // l1Get() just touched the entry in L1.
            l0Put(context.l0Key, *value, true);
            if(countIt)
            {
                count(spec.name, &CacheCounters::hitsL1);
                trace(context.config, "hit L1", spec, context);
            }
            return value;
        }
    }
    if(context.mode == NamespaceMode::FULL)
    {
        if(auto value = l2Get(context, spec))
        {
            auto cached = promote(context, spec, *value, l1);
            if(countIt)
            {
                count(spec.name, &CacheCounters::hitsL2);
                trace(context.config, "hit L2", spec, context);
            }
            return cached;
        }
    }
    if(countIt)
    {
        count(spec.name, &CacheCounters::misses);
        trace(context.config, "miss", spec, context);
    }
    return std::nullopt;
}

void UnifiedCache::afterWrite(StoreState& state, uint64_t bytes)
{
    const auto now = _tuning.clock();
    std::unique_lock<std::mutex> lock(state.mutex);
    const uint64_t resyncBytes
        = std::max<uint64_t>(state.maxBytes / CacheLimitDefaults::USAGE_RESYNC_DIVISOR, 1);
    if(state.usageKnown
       && (state.writesSinceScan >= _tuning.usageResyncWrites || state.bytesSinceScan >= resyncBytes
           || now - state.lastScan >= _tuning.usageResyncInterval))
    {
        // Other processes write the same root, and each advances only its own estimate; read
        // the store again so the caps hold across them (§8.7).
        state.usageKnown = false;
    }
    if(!state.usageKnown)
    {
        // Writes in between advance the estimate and each prune resets it (§8.7).
        lock.unlock();
        StoreUsage usage;
        const auto status = state.store->usage(usage);
        lock.lock();
        if(status == StoreStatus::OK)
        {
            state.bytes = usage.pinnedBytes + usage.rotatingBytes;
            state.entries = usage.pinnedEntries + usage.rotatingEntries;
        }
        else
        {
            state.bytes += bytes;
            state.entries += 1;
        }
        state.usageKnown = true;
        state.writesSinceScan = 0;
        state.bytesSinceScan = 0;
        state.lastScan = now;
    }
    else
    {
        // A replacement is counted as a new entry; the next prune corrects the overcount.
        state.bytes += bytes;
        state.entries += 1;
        ++state.writesSinceScan;
        state.bytesSinceScan += bytes;
    }

    if(state.placement.l1Kind == FilesystemKind::SHARED && state.placement.storeUrl.empty())
    {
        // Never prune a HIPDNN_CACHE_SHARED_L1 file root at runtime: only explicit prune does
        // (§8.8). A networked store (HIPDNN_CACHE_STORE_URL) prunes under its server lock (§8.7).
        return;
    }
    if(state.bytes <= state.maxBytes && state.entries <= state.maxEntries)
    {
        return;
    }
    if(state.pruneBackoff > 0)
    {
        --state.pruneBackoff;
        return;
    }
    // Prune below the caps, so the writes that follow do not each trigger a prune. The pinned
    // reserve is a share of the configured caps, not of the lower target, and its bytes have a
    // ceiling (§8.7).
    PruneTarget target;
    target.maxBytes = percentOf(state.maxBytes, PRUNE_LOW_WATER_PERCENT);
    target.maxEntries = percentOf(state.maxEntries, PRUNE_LOW_WATER_PERCENT);
    target.pinnedMaxBytes = CacheLimitDefaults::pinnedByteReserve(state.maxBytes);
    target.pinnedMaxEntries = percentOf(state.maxEntries, CacheLimitDefaults::PINNED_PERCENT);
    lock.unlock();

    PruneResult result;
    const auto pruned = state.store->prune(target, result);

    lock.lock();
    if(result.remainingKnown)
    {
        // As good as a fresh read of the store.
        state.bytes = result.remaining.pinnedBytes + result.remaining.rotatingBytes;
        state.entries = result.remaining.pinnedEntries + result.remaining.rotatingEntries;
        state.writesSinceScan = 0;
        state.bytesSinceScan = 0;
        state.lastScan = now;
    }
    else
    {
        state.bytes -= std::min(state.bytes, result.removedBytes);
        state.entries -= std::min(state.entries, result.removedEntries);
    }
    if(pruned == StoreStatus::OK)
    {
        if(state.bytes > state.maxBytes || state.entries > state.maxEntries)
        {
            // Still over with an exact count: nothing more could be removed (pinned entries
            // within their reserve). Do not walk the store again on every write.
            state.pruneBackoff = PRUNE_BACKOFF_WRITES;
        }
        return;
    }
    state.pruneBackoff = PRUNE_BACKOFF_WRITES;
    lock.unlock();
    logOnce(std::string("prune|") + state.identity + "|" + statusName(pruned),
            "unified cache: pruning " + state.store->describe() + " " + statusName(pruned)
                + "; retrying after " + std::to_string(PRUNE_BACKOFF_WRITES) + " writes",
            true);
}

CacheWrite UnifiedCache::l1Put(const Context& context,
                               const NamespaceSpec& spec,
                               ConstBytes value,
                               uint16_t flags,
                               PutMode mode)
{
    auto& state = *context.store;
    if(!prepareForWrite(context.store) || !writableNow(state))
    {
        return CacheWrite::MEMORY_ONLY;
    }
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(spec.code && !state.codeAllowed)
        {
            return CacheWrite::MEMORY_ONLY;
        }
    }

    const auto key = effectiveKey(context.saltedKey, context.key);
    const auto framed = frameCacheEntry(spec.name, spec.schemaVersion, flags, key, value);
    if(!framed)
    {
        count(spec.name, &CacheCounters::oversize);
        return CacheWrite::MEMORY_ONLY;
    }
    const auto address = addressFor(spec, key);

    auto status = state.store->put(address, *framed, mode);
    if(status == StoreStatus::UNSUPPORTED && mode == PutMode::IF_ABSENT && spec.replaceable)
    {
        // Without hard links a replaceable record stays in L0 rather than risk replacing another
        // writer's record (§8.8).
        return CacheWrite::MEMORY_ONLY;
    }
    if(status == StoreStatus::UNSUPPORTED && mode == PutMode::IF_ABSENT)
    {
        // A store that cannot keep-if-absent (no hard links) gets a replacing write: every
        // write of a write-once key carries equivalent bytes (§8.8).
        status = state.store->put(address, *framed, PutMode::REPLACE);
        if(status == StoreStatus::FAILED)
        {
            // Replacing can fail while a reader holds the file open (Windows); an equivalent
            // entry already in place is a success (§8.8).
            std::vector<uint8_t> existing;
            if(state.store->get(address, existing) == StoreStatus::OK
               && readFramedCacheEntry(existing, spec.name, spec.schemaVersion, key).check
                      == FrameCheck::OK)
            {
                return CacheWrite::KEPT_EXISTING;
            }
        }
    }

    switch(status)
    {
    case StoreStatus::OK:
        count(spec.name, &CacheCounters::writes);
        afterWrite(state, framed->size());
        markUsed(spec.name, address.digest);
        return CacheWrite::STORED;
    case StoreStatus::EXISTS:
        markUsed(spec.name, address.digest);
        return CacheWrite::KEPT_EXISTING;
    default:
        count(spec.name, &CacheCounters::writeFailures);
        logOnce("write|" + state.identity + "|" + statusName(status),
                "unified cache: writing " + state.store->describe() + " " + statusName(status)
                    + "; the value stays in process memory",
                true);
        return CacheWrite::FAILED;
    }
}

std::optional<CachedValue> UnifiedCache::get(const NamespaceSpec& spec, ConstBytes key)
{
    try
    {
        const auto context = resolve(spec, key);
        if(context.mode == NamespaceMode::OFF)
        {
            return std::nullopt;
        }
        auto found = lookup(context, spec, true);
        if(context.config.verify && found)
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            if(_pendingVerify.size() >= MAX_PENDING_VERIFY)
            {
                _pendingVerify.clear();
            }
            _pendingVerify[context.l0Key] = *found;
            return std::nullopt;
        }
        return found;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

CacheWrite UnifiedCache::put(const NamespaceSpec& spec,
                             ConstBytes key,
                             ConstBytes value,
                             uint16_t extraFlags,
                             std::optional<PutMode> modeOverride)
{
    try
    {
        const auto context = resolve(spec, key);
        if(context.mode == NamespaceMode::OFF)
        {
            return CacheWrite::SKIPPED;
        }
        if(value.size > entryLimit(spec))
        {
            // Not stored anywhere: an oversize entry would also crowd out L0 (§8.7).
            count(spec.name, &CacheCounters::oversize);
            l0Erase(context.l0Key);
            return CacheWrite::SKIPPED;
        }

        const auto mode
            = modeOverride.value_or(spec.replaceable ? PutMode::REPLACE : PutMode::IF_ABSENT);
        const auto flags = static_cast<uint16_t>(flagsFor(spec) | extraFlags);
        if(context.config.verify)
        {
            std::optional<CachedValue> expected;
            {
                const std::lock_guard<std::mutex> lock(_mutex);
                const auto it = _pendingVerify.find(context.l0Key);
                if(it != _pendingVerify.end())
                {
                    expected = std::move(it->second);
                    _pendingVerify.erase(it);
                }
            }
            if(expected && expected->bytes)
            {
                const bool sameNegative
                    = ((expected->flags ^ flags)
                       & hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_NEGATIVE)
                      == 0;
                const bool sameBytes
                    = hipdnn_data_sdk::utilities::cache::equalBytes(*expected->bytes, value);
                if(!sameNegative || !sameBytes)
                {
                    count(spec.name, &CacheCounters::verifyMismatches);
                    logOnce("verify|" + spec.name,
                            "unified cache: verification found a cached value in " + spec.name
                                + " that differs from a recomputed one; its key is incomplete",
                            true);
                }
            }
        }
        if(!context.config.verify && mode == PutMode::IF_ABSENT && l0Get(context.l0Key).has_value())
        {
            return CacheWrite::KEPT_EXISTING;
        }
        trace(context.config, "write", spec, context);
        auto result = CacheWrite::MEMORY_ONLY;
        if(l1Usable(context, spec))
        {
            result = l1Put(context, spec, value, flags, mode);
            if(result == CacheWrite::STORED)
            {
                l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, true);
            }
            else if(result == CacheWrite::KEPT_EXISTING)
            {
                if(spec.replaceable)
                {
                    if(auto existing = l1Get(context, spec))
                    {
                        l0Put(context.l0Key, *existing, true);
                    }
                }
                else
                {
                    l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, true);
                }
            }
            else if(result == CacheWrite::MEMORY_ONLY || result == CacheWrite::FAILED)
            {
                l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, false);
            }
        }
        else
        {
            l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, false);
        }
        // A record goes through the namespace's merge rule when it has one (§8.6).
        l2Write(context, spec, value, flags, spec.mergeRule ? &spec.mergeRule : nullptr);
        return result;
    }
    catch(...)
    {
        return CacheWrite::FAILED;
    }
}

CacheWrite UnifiedCache::merge(const NamespaceSpec& spec,
                               ConstBytes key,
                               ConstBytes value,
                               const RecordMergeRule& rule)
{
    try
    {
        if(!spec.replaceable)
        {
            return put(spec, key, value);
        }
        const auto context = resolve(spec, key);
        if(context.mode == NamespaceMode::OFF)
        {
            return CacheWrite::SKIPPED;
        }
        if(value.size > entryLimit(spec))
        {
            count(spec.name, &CacheCounters::oversize);
            return CacheWrite::SKIPPED;
        }
        // Another merge of this key in this process waits until this one has published its
        // result to L0, so a narrower result can never overwrite a wider one there (§7.4).
        const std::lock_guard<std::mutex> mergeLock(mergeLockFor(context.l0Key));
        const auto result = mergeLocked(context, spec, value, rule);
        l2Write(context, spec, value, flagsFor(spec), &rule);
        return result;
    }
    catch(...)
    {
        return CacheWrite::FAILED;
    }
}

CacheWrite UnifiedCache::mergeLocked(const Context& context,
                                     const NamespaceSpec& spec,
                                     ConstBytes value,
                                     const RecordMergeRule& rule)
{
    const auto flags = flagsFor(spec);
    const auto limit = entryLimit(spec);

    if(!l1Usable(context, spec) || !prepareForWrite(context.store) || !writableNow(*context.store))
    {
        // Merge against the value in process memory.
        const auto existing = l0Get(context.l0Key);
        std::optional<ConstBytes> existingView;
        if(existing && existing->bytes)
        {
            existingView = ConstBytes(*existing->bytes);
        }
        auto merged = rule(existingView, value);
        if(!merged)
        {
            return CacheWrite::KEPT_EXISTING;
        }
        if(merged->size() > limit)
        {
            count(spec.name, &CacheCounters::oversize);
            return CacheWrite::SKIPPED;
        }
        l0Put(context.l0Key, CachedValue{share(std::move(merged)), flags});
        return CacheWrite::MEMORY_ONLY;
    }

    auto& state = *context.store;
    const auto effective = effectiveKey(context.saltedKey, context.key);
    const auto address = addressFor(spec, effective);

    const auto outcome
        = mergeIntoStore(*state.store, address, spec, effective, value, rule, entryLimit(spec));
    if(outcome.oversized || outcome.framingFailed)
    {
        count(spec.name, &CacheCounters::oversize);
    }
    if(outcome.status != StoreStatus::OK)
    {
        count(spec.name, &CacheCounters::writeFailures);
        logOnce("merge|" + state.identity + "|" + statusName(outcome.status),
                "unified cache: merging into " + state.store->describe() + " "
                    + statusName(outcome.status),
                true);
        return CacheWrite::FAILED;
    }
    markUsed(spec.name, address.digest);
    if(outcome.replaced)
    {
        count(spec.name, &CacheCounters::writes);
        afterWrite(state, outcome.framedBytes);
    }
    if(outcome.finalValue)
    {
        l0Put(context.l0Key, CachedValue{outcome.finalValue, flags}, true);
    }
    else if(outcome.keptUnreadableExisting)
    {
        l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, false);
    }
    if(outcome.oversized)
    {
        return CacheWrite::SKIPPED;
    }
    return outcome.replaced ? CacheWrite::STORED : CacheWrite::KEPT_EXISTING;
}

void UnifiedCache::remove(const NamespaceSpec& spec, ConstBytes key)
{
    try
    {
        const auto context = resolve(spec, key);
        l0Erase(context.l0Key);
        if(context.store->store != nullptr && context.store->store->capabilities().writable)
        {
            context.store->store->remove(
                addressFor(spec, effectiveKey(context.saltedKey, context.key)));
        }
    }
    catch(...)
    {
        // Every failure is a miss later; nothing to report (§12).
        return;
    }
}

std::shared_ptr<const std::vector<uint8_t>> UnifiedCache::getOrCreate(const NamespaceSpec& spec,
                                                                      ConstBytes key,
                                                                      const ValueProducer& producer)
{
    std::shared_ptr<InFlight> flight;
    std::string l0Key;
    std::optional<CachedValue> cached;
    bool verify = false;
    try
    {
        const auto context = resolve(spec, key);
        verify = context.config.verify;
        if(context.mode != NamespaceMode::OFF)
        {
            cached = lookup(context, spec, true);
        }
        if(cached && !verify)
        {
            return cached->bytes;
        }

        l0Key = context.l0Key;
        bool leader = false;
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            auto& slot = _inFlight[l0Key];
            if(!slot)
            {
                slot = std::make_shared<InFlight>();
                leader = true;
            }
            flight = slot;
        }

        if(!leader)
        {
            std::unique_lock<std::mutex> lock(flight->mutex);
            flight->done.wait(lock, [&] { return flight->finished; });
            if(flight->result)
            {
                return flight->result;
            }
            // The leader's producer failed; this caller produces for itself.
            lock.unlock();
            return share(runProducer(producer));
        }
    }
    catch(...)
    {
        // Nothing was registered for this key, so there is nobody to release.
        return share(runProducer(producer));
    }

    // This thread leads the production for the key. Whatever happens below, waiters are
    // released and the slot is removed.
    struct Release
    {
        UnifiedCache& cache;
        const std::string& key;
        InFlight& flight;
        std::shared_ptr<const std::vector<uint8_t>> result;
        ~Release()
        {
            {
                const std::lock_guard<std::mutex> lock(flight.mutex);
                flight.finished = true;
                flight.result = result;
            }
            flight.done.notify_all();
            const std::lock_guard<std::mutex> lock(cache._mutex);
            cache._inFlight.erase(key);
        }
    } release{*this, l0Key, *flight, nullptr};

    try
    {
        const auto context = resolve(spec, key);
        // Another thread may have finished between the lookup and taking the lead.
        if(!verify && !cached && context.mode != NamespaceMode::OFF)
        {
            cached = lookup(context, spec, false);
        }
        if(cached && !verify)
        {
            release.result = cached->bytes;
            return release.result;
        }

        const auto start = std::chrono::steady_clock::now();
        auto produced = runProducer(producer);
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start);
        if(!produced)
        {
            return nullptr;
        }

        count(spec.name, &CacheCounters::produced);
        release.result = share(std::move(produced));
        if(verify && cached && cached->bytes && *cached->bytes != *release.result)
        {
            count(spec.name, &CacheCounters::verifyMismatches);
            logOnce("verify|" + spec.name,
                    "unified cache: verification found a cached value in " + spec.name
                        + " that differs from a recomputed one; its key is incomplete",
                    true);
        }
        if(context.mode == NamespaceMode::OFF)
        {
            return release.result;
        }
        if(elapsed >= spec.minCostToPersist)
        {
            put(spec, key, *release.result);
        }
        else if(release.result->size() <= entryLimit(spec))
        {
            l0Put(context.l0Key, CachedValue{release.result, flagsFor(spec)});
        }
        else
        {
            // Returned to the caller but not cached, like any oversize value (§8.7).
            count(spec.name, &CacheCounters::oversize);
        }
        return release.result;
    }
    catch(...)
    {
        return release.result;
    }
}

CacheInfo UnifiedCache::info()
{
    CacheInfo info;
    try
    {
        const auto config = _configSource();
        const auto state = storeFor(config);
        info.persistenceDisabled = config.persistenceDisabled;
        info.configuredRoot = config.root;
        info.l1Root = state->placement.l1Root;
        info.relocated = state->placement.relocated;
        info.placementSummary = state->placement.summary;
        info.placementWarnings = state->placement.warnings;
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            info.maxBytes = state->maxBytes;
            info.maxEntries = state->maxEntries;
            info.codeAllowed = state->codeAllowed && !state->unusable;
        }
        if(state->store != nullptr)
        {
            StoreUsage usage;
            if(state->store->usage(usage) == StoreStatus::OK)
            {
                info.usage = usage;
            }
        }
        for(const auto& slot : sourcesFor(config, *state))
        {
            L2SourceInfo source;
            source.url = redactStoreUrl(slot.source->url);
            source.origin = slot.origin;
            source.opened = openSource(*slot.source) != nullptr;
            {
                const std::lock_guard<std::mutex> lock(slot.source->mutex);
                source.refusal = slot.source->refusal;
            }
            info.l2Sources.push_back(std::move(source));
        }
        const auto writer = writerTarget(config, *state, false);
        info.l2Writer = config.l2Writer;
        info.l2WriterTarget = writer.store != nullptr ? redactStoreUrl(writer.url) : std::string();
        info.l2WriterRefusal = writer.refusal;
        const std::lock_guard<std::mutex> lock(_mutex);
        info.counters = _counters;
    }
    catch(...)
    {
        // Partial information is still useful to the caller.
        return info;
    }
    return info;
}

bool UnifiedCache::clear()
{
    try
    {
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _l0.clear();
            _l0Order.clear();
            _l0Bytes = 0;
        }
        const auto state = storeFor(_configSource());
        if(state->store == nullptr)
        {
            return true;
        }
        const auto status = state->store->clear();
        const std::lock_guard<std::mutex> lock(state->mutex);
        state->usageKnown = false;
        state->bytes = 0;
        state->entries = 0;
        return status == StoreStatus::OK || status == StoreStatus::MISS;
    }
    catch(...)
    {
        return false;
    }
}

CacheCounters UnifiedCache::counters(std::string_view nameSpace)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _counters.find(std::string(nameSpace));
        return found == _counters.end() ? CacheCounters{} : found->second;
    }
    catch(...)
    {
        return {};
    }
}

void UnifiedCache::registerNamespace(const NamespaceSpec& spec)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _namespaces[spec.name] = spec;
    }
    catch(...)
    {
        // Publish then needs the namespace named; nothing else depends on it.
        return;
    }
}

bool UnifiedCache::isLocalOnly(const std::string& nameSpace) const
{
    const auto& core = coreNamespaces();
    if(std::any_of(core.begin(), core.end(), [&](const NamespaceSpec& spec) {
           return spec.localOnly && spec.name == nameSpace;
       }))
    {
        return true;
    }
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _namespaces.find(nameSpace);
    return found != _namespaces.end() && found->second.localOnly;
}

void UnifiedCache::markUsed(const std::string& nameSpace, const Sha256Digest& digest)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    _used.emplace(nameSpace, digest);
}

void UnifiedCache::count(const std::string& nameSpace, uint64_t CacheCounters::*field)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    ++(_counters[nameSpace].*field);
}

void UnifiedCache::logOnce(const std::string& what, const std::string& message, bool warning)
{
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        if(!_logged.insert(what).second)
        {
            return;
        }
    }
    if(warning)
    {
        HIPDNN_BACKEND_LOG_WARN(message);
    }
    else
    {
        HIPDNN_BACKEND_LOG_INFO(message);
    }
}

void UnifiedCache::trace(const CacheConfig& config,
                         const char* event,
                         const NamespaceSpec& spec,
                         const Context& context)
{
    if(!config.trace)
    {
        return;
    }
    const auto digest = cacheEntryDigest(
        spec.name, spec.schemaVersion, effectiveKey(context.saltedKey, context.key));
    HIPDNN_BACKEND_LOG_INFO(std::string("unified cache: ") + event + " " + spec.name + " "
                            + toHex(digest).substr(0, 16));
}

} // namespace hipdnn_backend::cache
