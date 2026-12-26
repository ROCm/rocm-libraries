// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/UnifiedCache.hpp"

#include "cache/BackoffCacheStore.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/FileCacheStore.hpp"
#include "logging/Logging.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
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

/// The L1 store for one configured root, and what the core tracks about it.
struct UnifiedCache::StoreState
{
    std::string identity;
    Placement placement;
    /// A plugin store is published once under mutex and never replaced. During an open,
    /// concurrent callers (including synchronous log callbacks) use L0 without waiting.
    std::unique_ptr<ICacheStore> store;
    bool opening = false;
    std::chrono::steady_clock::time_point nextOpen;
    std::chrono::milliseconds openDelay = BackoffOptions{}.firstBackoff;
    uint64_t maxBytes = 0;
    uint64_t maxEntries = 0;
    /// The share of the caps that pinned entries keep (§8.7).
    uint64_t pinnedMaxBytes = 0;
    uint64_t pinnedMaxEntries = 0;

    std::mutex mutex;
    /// The root has been created for writing.
    bool prepared = false;
    /// Preparing the root failed; L1 is not used for this root in this process.
    bool unusable = false;
    /// Code may be read from and written to this root; false under secure execution (§9.3).
    bool codeAllowed = true;
    /// The root came from HIPDNN_CACHE_DIR and was not relocated, so it may be a symlink.
    bool allowSymlink = false;
    /// Usage estimate: read from the store, then advanced by each write and reduced by each
    /// prune, and read again every so many writes or so much time, since other processes write
    /// the same root (§8.7).
    bool usageKnown = false;
    uint64_t bytes = 0;
    uint64_t entries = 0;
    /// Writes and bytes since usage was last read from the store, and when it was read.
    uint64_t writesSinceScan = 0;
    uint64_t bytesSinceScan = 0;
    std::chrono::steady_clock::time_point lastScan;
    /// Writes left before pruning is attempted again after a prune that failed or timed out.
    uint64_t pruneBackoff = 0;
    /// The free-space floor in percent (0: no check), when free space is next checked, and
    /// whether it was below the floor (§8.7).
    uint64_t minFreePercent = CacheLimitDefaults::FREE_SPACE_FLOOR_PERCENT;
    std::chrono::steady_clock::time_point nextSpaceCheck;
    bool belowFreeSpaceFloor = false;
};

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

/// The bytes pinned entries may keep under a byte cap of @p maxBytes (§8.7).
uint64_t pinnedByteReserve(uint64_t maxBytes)
{
    return std::min(percentOf(maxBytes, CacheLimitDefaults::PINNED_PERCENT),
                    CacheLimitDefaults::PINNED_MAX_BYTES_CEILING);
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

/// " (<why>)" when @p status is a failure the store can explain, to append to a log message;
/// otherwise empty. Call it right after the store call that returned @p status, before any other
/// call on the store replaces its explanation.
std::string failureSuffix(const ICacheStore& store, StoreStatus status)
{
    if(status == StoreStatus::OK || status == StoreStatus::MISS || status == StoreStatus::EXISTS)
    {
        return {};
    }
    const auto detail = store.failureDetail();
    return detail.empty() ? std::string() : " (" + detail + ")";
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

std::unique_ptr<ICacheStore> defaultStore(const Placement& placement)
{
    if(!placement.storeUrl.empty())
    {
        return CacheStorePluginManager::defaultInstance().open(placement.storeUrl, true);
    }
    FileStoreOptions options;
    options.root = *placement.l1Root;
    options.relocated = placement.relocated;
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

std::optional<std::filesystem::space_info> filesystemSpace(const std::filesystem::path& root)
{
    std::error_code failed;
    const auto space = std::filesystem::space(root, failed);
    if(failed)
    {
        return std::nullopt;
    }
    return space;
}

Placement defaultPlacement(const CacheConfig& config, bool secureExecution)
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
        if(secureExecution)
        {
            networked.codeAllowed = false;
            networked.summary += "; code namespaces memory-only under secure execution";
        }
        return networked;
    }
    if(config.root.empty())
    {
        Placement none;
        none.summary = "no cache root could be resolved";
        return none;
    }
    auto inputs = placementInputsFromEnvironment(config.root, config.explicitRoot);
    inputs.secureExecution = secureExecution;
    return resolvePlacement(inputs);
}

Placement defaultPlacement(const CacheConfig& config)
{
    return defaultPlacement(config, hipdnn_data_sdk::utilities::isSecureExecution());
}

UnifiedCache& UnifiedCache::instance()
{
    // Intentionally leaked: a static destructor would run at exit before plugins and other
    // static destructors that may still use the cache are torn down.
    static auto* s_cache = new UnifiedCache(
        resolveCacheConfig,
        [](const CacheConfig& config) { return defaultPlacement(config); },
        defaultStore,
        defaultPrepareRoot);
    return *s_cache;
}

UnifiedCache::UnifiedCache(ConfigSource configSource,
                           PlacementResolver placementResolver,
                           StoreFactory storeFactory,
                           RootPreparer rootPreparer,
                           CacheTuning tuning)
    : _configSource(std::move(configSource))
    , _placementResolver(std::move(placementResolver))
    , _storeFactory(std::move(storeFactory))
    , _rootPreparer(std::move(rootPreparer))
    , _tuning(std::move(tuning))
    , _l0MaxBytes(_tuning.l0MaxBytes)
    , _l0MaxEntries(_tuning.l0MaxEntries)
{
}

std::shared_ptr<UnifiedCache::StoreState> UnifiedCache::makeStoreState(const CacheConfig& config,
                                                                       const std::string& identity)
{
    // Placement reads the filesystem but creates nothing (C3).
    auto state = std::make_shared<StoreState>();
    state->identity = identity;
    state->placement = _placementResolver(config);
    state->codeAllowed = state->placement.codeAllowed;
    state->allowSymlink = config.explicitRoot && !state->placement.relocated;
    if(state->placement.l1Root && state->placement.storeUrl.empty())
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

void UnifiedCache::openPluginStore(StoreState& state)
{
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(state.store || state.opening || _tuning.clock() < state.nextOpen)
        {
            return;
        }
        state.opening = true;
    }

    // The C9 wrapper can only handle failures *after* a successful open. Back off here
    // as well, without holding either cache mutex while a plugin or logger calls out.
    const auto tryOpen = [&]() -> std::unique_ptr<ICacheStore> {
        try
        {
            return _storeFactory(state.placement);
        }
        catch(...)
        {
            // Use the same retry path as a failed open. Exception text may contain credentials.
            return nullptr;
        }
    };
    auto opened = tryOpen();
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.opening = false;
        if(opened)
        {
            state.store = std::move(opened);
            return;
        }
        state.nextOpen = _tuning.clock() + state.openDelay;
        state.openDelay = std::min(state.openDelay * 2, BackoffOptions{}.maxBackoff);
    }
    logOnce("open|" + state.identity,
            "unified cache: cannot open " + redactStoreUrl(state.placement.storeUrl)
                + "; using process memory and retrying on later accesses",
            true);
}

std::shared_ptr<UnifiedCache::StoreState> UnifiedCache::storeFor(const CacheConfig& config)
{
    std::string identity;
    if(config.persistenceDisabled)
    {
        identity = "disabled";
    }
    else if(!config.storeUrl.empty())
    {
        identity = "url|" + config.storeUrl + "|rev="
                   + std::to_string(CacheStorePluginManager::defaultInstance().pathConfigRevision())
                   + "|env=" + hipdnn_data_sdk::utilities::getSecureEnv("HIPDNN_CACHE_PLUGIN_DIR");
    }
    else if(!config.root.empty())
    {
        identity = pathText(config.root) + (config.explicitRoot ? "|explicit" : "|default");
    }
    else
    {
        identity = "no-root";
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
    if(!existing)
    {
        auto state = makeStoreState(config, identity);
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto [it, inserted] = _stores.try_emplace(identity);
        if(inserted)
        {
            it->second.swap(state);
        }
        existing = it->second;
    }
    else
    {
        // Storage identity is the root; limits follow the environment on every lookup (§11.2).
        applyLimits(*existing, config);
    }
    if(!existing->placement.storeUrl.empty())
    {
        openPluginStore(*existing);
    }
    return existing;
}

UnifiedCache::Context UnifiedCache::resolve(const NamespaceSpec& spec, ConstBytes key)
{
    Context context;
    context.config = _configSource();
    applyL0Limits(context.config);
    context.mode = context.config.modeFor(spec.name);
    context.store = storeFor(context.config);
    if(spec.localOnly)
    {
        // A shared file root kept by HIPDNN_CACHE_SHARED_L1 has no store URL. Conversely,
        // a relocated L1 on local scratch is safe even if the configured root was NFS.
        const auto& placement = context.store->placement;
        const bool shared
            = placement.l1Kind == FilesystemKind::SHARED || !placement.storeUrl.empty();
        context.mode
            = std::min(context.mode, shared ? NamespaceMode::MEMORY : NamespaceMode::LOCAL);
    }
    if(context.config.persistenceDisabled || spec.memoryOnly)
    {
        context.mode = std::min(context.mode, NamespaceMode::MEMORY);
    }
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
    if(context.mode == NamespaceMode::OFF || context.mode == NamespaceMode::MEMORY)
    {
        return false;
    }
    const std::lock_guard<std::mutex> lock(context.store->mutex);
    return state.store && !state.unusable && (!spec.code || state.codeAllowed);
}

uint64_t UnifiedCache::entryLimit(const NamespaceSpec& spec, const CacheConfig& config)
{
    const auto& configured = spec.code ? config.maxCodeEntryBytes : config.maxRecordEntryBytes;
    if(configured)
    {
        return *configured;
    }
    if(spec.maxEntryBytes != 0)
    {
        return spec.maxEntryBytes;
    }
    return spec.code ? CacheLimitDefaults::MAX_CODE_BYTES : CacheLimitDefaults::MAX_RECORD_BYTES;
}

void UnifiedCache::applyLimits(StoreState& state, const CacheConfig& config)
{
    const auto maxBytes = config.maxBytes.value_or(CacheLimitDefaults::MAX_BYTES);
    const auto maxEntries = config.maxEntries.value_or(CacheLimitDefaults::MAX_ENTRIES);
    // A configured pinned reserve replaces the default share, but never exceeds its cap.
    const auto pinnedMaxBytes
        = std::min(config.pinnedMaxBytes.value_or(pinnedByteReserve(maxBytes)), maxBytes);
    const auto pinnedMaxEntries = std::min(
        config.pinnedMaxEntries.value_or(percentOf(maxEntries, CacheLimitDefaults::PINNED_PERCENT)),
        maxEntries);
    const auto minFreePercent
        = config.minFreePercent.value_or(CacheLimitDefaults::FREE_SPACE_FLOOR_PERCENT);
    const std::lock_guard<std::mutex> lock(state.mutex);
    if(maxBytes < state.maxBytes || maxEntries < state.maxEntries)
    {
        // A lowered cap takes effect at the next write, not after a back-off.
        state.pruneBackoff = 0;
    }
    state.maxBytes = maxBytes;
    state.maxEntries = maxEntries;
    state.pinnedMaxBytes = pinnedMaxBytes;
    state.pinnedMaxEntries = pinnedMaxEntries;
    if(minFreePercent != state.minFreePercent)
    {
        // A changed floor is checked at the next write; a floor of 0 is never checked.
        state.minFreePercent = minFreePercent;
        state.nextSpaceCheck = {};
        state.belowFreeSpaceFloor = false;
    }
}

void UnifiedCache::applyL0Limits(const CacheConfig& config)
{
    _l0MaxBytes.store(config.l0MaxBytes.value_or(_tuning.l0MaxBytes), std::memory_order_relaxed);
    _l0MaxEntries.store(config.l0MaxEntries.value_or(_tuning.l0MaxEntries),
                        std::memory_order_relaxed);
}

std::mutex& UnifiedCache::mergeLockFor(const std::string& l0Key)
{
    return _mergeLocks[std::hash<std::string>{}(l0Key) % MERGE_LOCK_STRIPES];
}

bool UnifiedCache::prepareForWrite(const std::shared_ptr<StoreState>& statePtr)
{
    auto& state = *statePtr;
    bool prepared = false;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(state.unusable)
        {
            return false;
        }
        if(!state.placement.l1Root)
        {
            return true;
        }
        prepared = state.prepared;
    }
    if(prepared)
    {
        return !state.placement.relocated || inspectStore(state) == RelocatedState::READY;
    }

    // Create a missing root only on the first write (C3).
    const auto directory
        = _rootPreparer(*state.placement.l1Root, state.allowSymlink, state.placement.relocated);
    const bool usable = directory == DirectoryState::DIRECTORY;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(state.unusable)
        {
            return false;
        }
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
    if(state.minFreePercent == 0)
    {
        return true;
    }
    if(now >= state.nextSpaceCheck && state.placement.l1Root)
    {
        state.nextSpaceCheck = now + SPACE_CHECK_INTERVAL;
        const auto floorPercent = state.minFreePercent;
        const auto root = *state.placement.l1Root;
        lock.unlock();
        const auto space = _tuning.freeSpace(root);
        lock.lock();
        if(space && space->capacity > 0)
        {
            const bool below = space->available < percentOf(space->capacity, floorPercent);
            if(below && !state.belowFreeSpaceFloor)
            {
                lock.unlock();
                logOnce("free-space|" + state.identity,
                        "unified cache: less than " + std::to_string(floorPercent)
                            + "% free space under " + pathText(root)
                            + "; new entries stay in process memory until space recovers"
                              " (HIPDNN_CACHE_MIN_FREE_PERCENT)",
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

bool UnifiedCache::l0Put(const std::string& l0Key,
                         const CachedValue& value,
                         bool inL1,
                         PutMode mode)
{
    // The key is held twice, in the map and in the recency list, and every entry has a fixed
    // overhead, so empty values (negative entries) count against the budget too.
    const auto valueBytes = static_cast<uint64_t>(value.bytes ? value.bytes->size() : 0);
    const auto cost
        = valueBytes + 2 * static_cast<uint64_t>(l0Key.size()) + L0_ENTRY_OVERHEAD_BYTES;
    const auto now = inL1 ? _tuning.clock() : std::chrono::steady_clock::time_point{};
    const auto maxBytes = _l0MaxBytes.load(std::memory_order_relaxed);
    const auto maxEntries = _l0MaxEntries.load(std::memory_order_relaxed);
    const bool keep = cost <= maxBytes;
    const std::lock_guard<std::mutex> lock(_mutex);
    const auto found = _l0.find(l0Key);
    if(found != _l0.end())
    {
        if(mode == PutMode::IF_ABSENT)
        {
            _l0Order.splice(_l0Order.end(), _l0Order, found->second.position);
            return false;
        }
        _l0Bytes -= found->second.cost;
        if(!keep)
        {
            // Too large to keep, and the old value must not be served in its place.
            _l0Order.erase(found->second.position);
            _l0.erase(found);
        }
        else
        {
            found->second.value = value;
            found->second.cost = cost;
            found->second.inL1 = inL1;
            found->second.lastL1Touch = now;
            _l0Order.splice(_l0Order.end(), _l0Order, found->second.position);
            _l0Bytes += cost;
        }
    }
    else if(keep)
    {
        _l0Order.push_back(l0Key);
        _l0.emplace(l0Key, L0Entry{value, std::prev(_l0Order.end()), cost, inL1, now});
        _l0Bytes += cost;
    }
    // Evicting even when nothing was added lets a lowered cap take effect.
    while((_l0Bytes > maxBytes || static_cast<uint64_t>(_l0.size()) > maxEntries)
          && !_l0Order.empty())
    {
        const auto oldest = _l0.find(_l0Order.front());
        _l0Bytes -= oldest->second.cost;
        _l0.erase(oldest);
        _l0Order.pop_front();
    }
    return true;
}

UnifiedCache::RelocatedState UnifiedCache::inspectStore(StoreState& state)
{
    bool prepared = false;
    {
        const std::lock_guard<std::mutex> lock(state.mutex);
        if(!state.store || state.unusable)
        {
            return RelocatedState::UNUSABLE;
        }
        prepared = state.prepared;
    }
    if(!state.placement.relocated || !state.placement.l1Root || !_tuning.relocatedRootChecker)
    {
        return RelocatedState::READY;
    }
    const auto directory = _tuning.relocatedRootChecker(*state.placement.l1Root);
    // Only latch a missing directory if this check began after preparation. A concurrent
    // first write can finish between a not-found result and reacquiring the lock.
    if(directory == DirectoryState::MISSING && !prepared)
    {
        return RelocatedState::MISSING;
    }
    if(directory != DirectoryState::DIRECTORY)
    {
        {
            const std::lock_guard<std::mutex> lock(state.mutex);
            state.prepared = false;
            state.unusable = true;
        }
        logOnce("relocated-read|" + state.identity + "|" + pathText(*state.placement.l1Root),
                "unified cache: cannot use relocated directory " + pathText(*state.placement.l1Root)
                    + " (" + toString(directory) + ")",
                true);
        return RelocatedState::UNUSABLE;
    }
    const std::lock_guard<std::mutex> lock(state.mutex);
    if(state.unusable)
    {
        return RelocatedState::UNUSABLE;
    }
    state.prepared = true;
    return RelocatedState::READY;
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
    if(inspectStore(state) != RelocatedState::READY)
    {
        return std::nullopt;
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
                    + failureSuffix(*state.store, status) + "; treating as a miss",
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
    state.store->touch(address);
    return CachedValue{copyBytes(entry.value), entry.flags};
}

std::optional<CachedValue>
    UnifiedCache::lookup(const Context& context, const NamespaceSpec& spec, bool countIt)
{
    bool touchL1 = false;
    if(auto value = l0Get(context.l0Key, &touchL1))
    {
        if(touchL1 && l1Usable(context, spec)
           && inspectStore(*context.store) == RelocatedState::READY)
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
    if(l1Usable(context, spec))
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
    if(countIt)
    {
        count(spec.name, &CacheCounters::misses);
        trace(context.config, "miss", spec, context);
    }
    return std::nullopt;
}

void UnifiedCache::afterWrite(StoreState& state, uint64_t bytes)
{
    if(state.placement.l1Kind == FilesystemKind::SHARED && state.placement.storeUrl.empty())
    {
        // A shared file root is never pruned at runtime (§8.8). Don't make every rank
        // walk the entire NFS tree to compute a usage estimate it will never use.
        return;
    }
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
    // reserve is a share of the configured caps, not of the lower target (§8.7).
    PruneTarget target;
    target.maxBytes = std::max(percentOf(state.maxBytes, PRUNE_LOW_WATER_PERCENT),
                               std::min(bytes, state.maxBytes));
    target.maxEntries = std::max<uint64_t>(percentOf(state.maxEntries, PRUNE_LOW_WATER_PERCENT),
                                           state.maxEntries > 0 ? 1U : 0U);
    target.pinnedMaxBytes = state.pinnedMaxBytes;
    target.pinnedMaxEntries = state.pinnedMaxEntries;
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
    auto why = failureSuffix(*state.store, status);
    if(status == StoreStatus::UNSUPPORTED && mode == PutMode::IF_ABSENT)
    {
        if(spec.replaceable)
        {
            // A replaceable plugin record written with IF_ABSENT cannot fall back to replacing
            // another writer's record (§8.8); memoize in process memory (L0) instead.
            return CacheWrite::MEMORY_ONLY;
        }
        // A store that cannot keep-if-absent (no hard links) gets a replacing write: every
        // write of a write-once key carries equivalent bytes (§8.8).
        status = state.store->put(address, *framed, PutMode::REPLACE);
        why = failureSuffix(*state.store, status);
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
        return CacheWrite::STORED;
    case StoreStatus::EXISTS:
        return CacheWrite::KEPT_EXISTING;
    default:
        count(spec.name, &CacheCounters::writeFailures);
        logOnce("write|" + state.identity + "|" + statusName(status),
                "unified cache: writing " + state.store->describe() + " " + statusName(status) + why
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
        const auto mode
            = modeOverride.value_or(spec.replaceable ? PutMode::REPLACE : PutMode::IF_ABSENT);
        if(value.size > entryLimit(spec, context.config))
        {
            count(spec.name, &CacheCounters::oversize);
            if(mode == PutMode::REPLACE)
            {
                l0Erase(context.l0Key);
            }
            return CacheWrite::SKIPPED;
        }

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
        if(mode == PutMode::IF_ABSENT && l0Get(context.l0Key).has_value())
        {
            return CacheWrite::KEPT_EXISTING;
        }
        // The fast-path lookup above avoids a copy or L1 call, but is not a reservation.
        // Recheck under the insertion lock, including when an attempted L1 write failed.
        const auto memoize = [&] {
            return l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, false, mode);
        };
        if(!l1Usable(context, spec))
        {
            trace(context.config, "write L0", spec, context);
            return memoize() ? CacheWrite::MEMORY_ONLY : CacheWrite::KEPT_EXISTING;
        }
        trace(context.config, "write", spec, context);
        const auto written = l1Put(context, spec, value, flags, mode);
        if(written == CacheWrite::STORED)
        {
            l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, true);
        }
        else if(written == CacheWrite::KEPT_EXISTING)
        {
            if(auto existing = l1Get(context, spec))
            {
                l0Put(context.l0Key, *existing, true);
            }
            else if(!spec.replaceable && !context.config.verify)
            {
                // Only immutable entries have equivalent bytes. Never publish the losing
                // writer's replaceable value when the winner cannot be read back.
                memoize();
            }
        }
        else if((written == CacheWrite::MEMORY_ONLY || written == CacheWrite::FAILED) && !memoize())
        {
            return CacheWrite::KEPT_EXISTING;
        }
        return written;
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
        if(value.size > entryLimit(spec, context.config))
        {
            count(spec.name, &CacheCounters::oversize);
            return CacheWrite::SKIPPED;
        }
        const auto flags = flagsFor(spec);
        const auto limit = entryLimit(spec, context.config);
        // Another merge of this key in this process waits until this one has published its
        // result to L0, so a narrower result can never overwrite a wider one there (§7.4).
        const std::lock_guard<std::mutex> mergeLock(mergeLockFor(context.l0Key));

        if(!l1Usable(context, spec) || !prepareForWrite(context.store)
           || !writableNow(*context.store))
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

        // What ends up stored, for L0: the merged value, or the existing one if kept.
        std::shared_ptr<const std::vector<uint8_t>> finalValue;
        bool replaced = false;
        bool framingFailed = false;
        bool oversized = false;
        uint64_t framedBytes = 0;
        bool keepUnreadableExisting = false;
        const MergeResolver resolver = [&](const std::optional<std::vector<uint8_t>>& existingFrame)
            -> std::optional<std::vector<uint8_t>> {
            finalValue.reset();
            replaced = false;
            framingFailed = false;
            oversized = false;
            framedBytes = 0;
            keepUnreadableExisting = false;
            std::optional<ConstBytes> existingValue;
            if(existingFrame)
            {
                const auto existingEntry = readFramedCacheEntry(
                    *existingFrame, spec.name, spec.schemaVersion, effective);
                if(existingEntry.check == FrameCheck::OK)
                {
                    existingValue = existingEntry.value;
                }
                else if(!isCorruptFrameCheck(existingEntry.check))
                {
                    keepUnreadableExisting = true;
                    replaced = false;
                    return std::nullopt;
                }
            }
            auto merged = rule(existingValue, value);
            if(!merged || merged->size() > limit)
            {
                // Keep the existing record; an oversized result is not stored anywhere (§8.7).
                oversized = merged.has_value();
                finalValue = existingValue ? copyBytes(*existingValue) : nullptr;
                replaced = false;
                return std::nullopt;
            }
            auto framed = frameCacheEntry(spec.name, spec.schemaVersion, flags, effective, *merged);
            if(!framed)
            {
                framingFailed = true;
                return std::nullopt;
            }
            finalValue = share(std::move(merged));
            replaced = true;
            framedBytes = framed->size();
            return framed;
        };

        auto status = state.store->merge(address, resolver);
        auto why = failureSuffix(*state.store, status);
        if(status == StoreStatus::UNSUPPORTED)
        {
            // No atomic merge on this store: read, resolve, write (§7.4). A record that cannot
            // be read is not treated as absent, or the rule would overwrite a record it never
            // saw.
            std::vector<uint8_t> existing;
            const auto read = state.store->get(address, existing);
            if(read == StoreStatus::OK || read == StoreStatus::MISS)
            {
                std::optional<std::vector<uint8_t>> existingFrame;
                if(read == StoreStatus::OK)
                {
                    existingFrame = std::move(existing);
                }
                auto toStore = resolver(existingFrame);
                status = toStore ? state.store->put(address, *toStore, PutMode::REPLACE)
                                 : StoreStatus::OK;
                why = failureSuffix(*state.store, status);
            }
            else
            {
                status = read;
                why = failureSuffix(*state.store, read);
                replaced = false;
            }
        }

        if(framingFailed || oversized)
        {
            count(spec.name, &CacheCounters::oversize);
        }
        if(status != StoreStatus::OK)
        {
            count(spec.name, &CacheCounters::writeFailures);
            logOnce("merge|" + state.identity + "|" + statusName(status),
                    "unified cache: merging into " + state.store->describe() + " "
                        + statusName(status) + why,
                    true);
            return CacheWrite::FAILED;
        }
        if(replaced)
        {
            count(spec.name, &CacheCounters::writes);
            afterWrite(state, framedBytes);
        }
        if(finalValue)
        {
            l0Put(context.l0Key, CachedValue{finalValue, flags}, true);
        }
        else if(keepUnreadableExisting)
        {
            l0Put(context.l0Key, CachedValue{copyBytes(value), flags}, false);
        }
        if(oversized || framingFailed)
        {
            return CacheWrite::SKIPPED;
        }
        return replaced ? CacheWrite::STORED : CacheWrite::KEPT_EXISTING;
    }
    catch(...)
    {
        return CacheWrite::FAILED;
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
        else if(release.result->size() <= entryLimit(spec, context.config))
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
        const auto relState = inspectStore(*state);
        info.persistenceDisabled = config.persistenceDisabled;
        info.configuredRoot = config.root;
        info.l1Root = state->placement.l1Root;
        info.storeUrl = state->placement.storeUrl;
        info.relocated = state->placement.relocated;
        info.placementSummary = state->placement.summary;
        info.placementWarnings = state->placement.warnings;
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            info.maxBytes = state->maxBytes;
            info.maxEntries = state->maxEntries;
            info.codeAllowed = state->codeAllowed && !state->unusable;
            info.storeOpened = (state->store != nullptr && !state->unusable
                                && relState != RelocatedState::UNUSABLE);
        }
    }
    catch(...)
    {
        // Partial information is still useful to the caller.
        return info;
    }
    return info;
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
