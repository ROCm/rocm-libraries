// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheConfig.hpp"
#include "cache/CachePlacement.hpp"
#include "cache/CacheStore.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// @file UnifiedCache.hpp
/// @brief The backend-owned unified cache core (RFC 0026 §8.1).
///
/// Consumers store opaque values under opaque keys in their own namespaces. The core frames and
/// verifies every entry (§8.2), keeps decoded values in process memory (L0), places and uses the
/// node-local tier (L1) according to the filesystem rules (§9.2), bounds L1
/// (§8.7), and counts and logs what happens (§12). Every failure is a miss; nothing here throws
/// to a caller.
namespace hipdnn_backend::cache
{

/// What a namespace stores and how (RFC 0026 §7.3, §8.7).
struct NamespaceSpec
{
    /// For example "plugins/hip_kernel/code". Components of [a-z0-9_-] separated by '/'.
    std::string name;
    /// Bumped whenever the namespace's key or value format changes.
    uint32_t schemaVersion = 1;
    /// Pinned namespaces hold records that cost a sweep to remake (§8.7).
    bool pinned = false;
    /// Replaceable records (true) or write-once values with equivalent bytes per key (false).
    bool replaceable = false;
    /// Values are code that runs on the GPU; under secure execution they stay in memory (§9.3).
    bool code = false;
    /// Keep entries in process memory (L0) only, never writing or reading persistent tiers.
    bool memoryOnly = false;
    /// A larger value is not stored. 0 picks the default for records or code (§8.7).
    uint64_t maxEntryBytes = 0;
    /// getOrCreate() does not persist a value whose producer ran faster than this (§12).
    std::chrono::microseconds minCostToPersist{0};
    /// Entries describe this node only, such as file digests keyed by inode and mtime. They stay
    /// in process memory when L1 is replaced by a shared/networked store (§8.5).
    bool localOnly = false;
};

/// A cached value as a consumer sees it.
struct CachedValue
{
    std::shared_ptr<const std::vector<uint8_t>> bytes;
    /// The CacheEntryFlags it was written with.
    uint16_t flags = 0;
};

/// Per-namespace counters (§12).
struct CacheCounters
{
    uint64_t hitsL0 = 0;
    uint64_t hitsL1 = 0;
    uint64_t misses = 0;
    uint64_t writes = 0;
    uint64_t writeFailures = 0;
    /// Entries found damaged, foreign or under another key; each is a miss.
    uint64_t badEntries = 0;
    /// Values not persisted because they exceeded the namespace's entry limit.
    uint64_t oversize = 0;
    /// Verification mode found a cached value that differs from a recomputed one.
    uint64_t verifyMismatches = 0;
    /// Producers that ran and whose value was used (cache misses that cost work).
    uint64_t produced = 0;
};

/// Current cache configuration and placement metadata (§11.2).
struct CacheInfo
{
    bool persistenceDisabled = false;
    std::filesystem::path configuredRoot;
    std::optional<std::filesystem::path> l1Root;
    std::string storeUrl;
    bool storeOpened = false;
    bool relocated = false;
    bool codeAllowed = true;
    std::string placementSummary;
    std::vector<std::string> placementWarnings;
    uint64_t maxBytes = 0;
    uint64_t maxEntries = 0;
};

/// The outcome of a write. Every non-OK outcome leaves the value uncached, never wrong.
enum class CacheWrite
{
    STORED,
    /// A write-once entry already held the value, or the merge rule kept the existing record.
    KEPT_EXISTING,
    /// Stored in process memory only, by mode, placement, size or cost.
    MEMORY_ONLY,
    /// The namespace is off.
    SKIPPED,
    FAILED,
};

/// Decides what a replaceable record becomes when a new value meets an existing one. Receives
/// the existing value, if a valid one exists, and the new value; returns the value to store, or
/// nothing to keep the existing one.
using RecordMergeRule = std::function<std::optional<std::vector<uint8_t>>(
    const std::optional<hipdnn_data_sdk::utilities::cache::ConstBytes>& existing,
    hipdnn_data_sdk::utilities::cache::ConstBytes incoming)>;

/// Produces a value on a miss, or nothing if it cannot (the failure is not cached).
using ValueProducer = std::function<std::optional<std::vector<uint8_t>>()>;

/// The space of the filesystem that holds @p root, or nothing if it cannot be read.
std::optional<std::filesystem::space_info> filesystemSpace(const std::filesystem::path& root);

/// Resolves L1 placement for @p config under @p secureExecution (§8.3, §9.2, §9.3).
Placement defaultPlacement(const CacheConfig& config, bool secureExecution);

/// Resolves L1 placement for @p config using the current process's secure-execution state.
Placement defaultPlacement(const CacheConfig& config);

/// The core's default process-memory limits and its L1 bookkeeping intervals. The defaults are
/// the limits of §8.7; `HIPDNN_CACHE_L0_MAX_SIZE` and `HIPDNN_CACHE_L0_MAX_ENTRIES` override the
/// L0 caps per lookup. Tests inject smaller ones, a clock and filesystem space they control.
struct CacheTuning
{
    uint64_t l0MaxBytes = CacheLimitDefaults::L0_MAX_BYTES;
    uint64_t l0MaxEntries = CacheLimitDefaults::L0_MAX_ENTRIES;
    /// An L0 hit on an entry that is also in L1 refreshes its L1 recency at most this often.
    std::chrono::steady_clock::duration l1TouchInterval = CacheLimitDefaults::L1_TOUCH_INTERVAL;
    /// L1 usage is re-read from the store after this many writes or this long since the last
    /// read, whichever comes first.
    uint64_t usageResyncWrites = CacheLimitDefaults::USAGE_RESYNC_WRITES;
    std::chrono::steady_clock::duration usageResyncInterval
        = CacheLimitDefaults::USAGE_RESYNC_INTERVAL;
    std::function<std::chrono::steady_clock::time_point()> clock
        = [] { return std::chrono::steady_clock::now(); };
    /// Rechecks the private relocated directory before L1 access, even after a write (§9.2).
    std::function<DirectoryState(const std::filesystem::path&)> relocatedRootChecker
        = checkRelocatedDirectory;
    /// Reports the filesystem space under an L1 root, for the free-space floor (§8.7).
    std::function<std::optional<std::filesystem::space_info>(const std::filesystem::path&)>
        freeSpace = filesystemSpace;
};

class UnifiedCache
{
public:
    /// Builds the store for a placement's L1 root.
    using StoreFactory = std::function<std::unique_ptr<ICacheStore>(const Placement&)>;
    using ConfigSource = std::function<CacheConfig()>;
    using PlacementResolver = std::function<Placement(const CacheConfig&)>;
    /// Creates a store root on first write (§9.2). @p allowSymlink is true only for an explicit
    /// HIPDNN_CACHE_DIR; a relocated root may never be a symlink. @p relocated is true for a
    /// root moved off a shared filesystem, which must be private to this user (§9.2).
    using RootPreparer = std::function<DirectoryState(
        const std::filesystem::path&, bool allowSymlink, bool relocated)>;

    /// The process-wide cache, configured from the environment. Never destroyed, so it stays
    /// usable from other static destructors and plugin teardown at exit.
    static UnifiedCache& instance();

    /// A cache with injected configuration, placement and stores, for tests.
    UnifiedCache(ConfigSource configSource,
                 PlacementResolver placementResolver,
                 StoreFactory storeFactory,
                 RootPreparer rootPreparer,
                 CacheTuning tuning = {});

    UnifiedCache(const UnifiedCache&) = delete;
    UnifiedCache& operator=(const UnifiedCache&) = delete;

    /// Looks @p key up in @p spec's namespace: L0, then L1.
    std::optional<CachedValue> get(const NamespaceSpec& spec,
                                   hipdnn_data_sdk::utilities::cache::ConstBytes key);

    /// Stores @p value. Write-once namespaces keep an existing entry; replaceable ones are
    /// overwritten unless @p modeOverride requests PutMode::IF_ABSENT (§11.3). @p extraFlags may
    /// add CACHE_ENTRY_NEGATIVE.
    CacheWrite put(const NamespaceSpec& spec,
                   hipdnn_data_sdk::utilities::cache::ConstBytes key,
                   hipdnn_data_sdk::utilities::cache::ConstBytes value,
                   uint16_t extraFlags = 0,
                   std::optional<PutMode> modeOverride = std::nullopt);

    /// Stores @p value in a replaceable namespace through @p rule, as one step on stores with
    /// atomicMerge (§7.4, §8.3).
    CacheWrite merge(const NamespaceSpec& spec,
                     hipdnn_data_sdk::utilities::cache::ConstBytes key,
                     hipdnn_data_sdk::utilities::cache::ConstBytes value,
                     const RecordMergeRule& rule);

    /// Returns the cached value, or runs @p producer once per key in this process, caches its
    /// value and returns it (§8.5). Concurrent callers for the same key wait for the first. In
    /// verification mode the producer always runs and a differing cached value is counted and
    /// logged (§12). Returns nothing only if the producer fails.
    std::shared_ptr<const std::vector<uint8_t>>
        getOrCreate(const NamespaceSpec& spec,
                    hipdnn_data_sdk::utilities::cache::ConstBytes key,
                    const ValueProducer& producer);

    /// Current cache configuration and placement metadata. Never scans store contents.
    CacheInfo info();

    /// The counters for @p nameSpace.
    CacheCounters counters(std::string_view nameSpace);

private:
    struct StoreState;
    struct InFlight;

    enum class RelocatedState
    {
        READY,
        MISSING,
        UNUSABLE,
    };

    struct Context
    {
        CacheConfig config;
        NamespaceMode mode = NamespaceMode::FULL;
        std::shared_ptr<StoreState> store;
        /// The key after the salt; empty if no salt applies.
        std::vector<uint8_t> saltedKey;
        hipdnn_data_sdk::utilities::cache::ConstBytes key;
        std::string l0Key;
    };

    Context resolve(const NamespaceSpec& spec, hipdnn_data_sdk::utilities::cache::ConstBytes key);
    std::shared_ptr<StoreState> storeFor(const CacheConfig& config);
    std::shared_ptr<StoreState> makeStoreState(const CacheConfig& config,
                                               const std::string& identity);
    void openPluginStore(StoreState& state);
    static bool l1Usable(const Context& context, const NamespaceSpec& spec);
    RelocatedState inspectStore(StoreState& state);
    bool prepareForWrite(const std::shared_ptr<StoreState>& state);
    bool writableNow(StoreState& state);
    /// The largest value @p spec stores: the configured limit for code or records, else the
    /// namespace's own limit, else the default (§8.7).
    static uint64_t entryLimit(const NamespaceSpec& spec, const CacheConfig& config);
    /// Sets the caps of @p state from @p config, under the state's mutex (§8.7, §11.2).
    static void applyLimits(StoreState& state, const CacheConfig& config);
    /// Sets the L0 caps from @p config, or from the tuning defaults when it sets none.
    void applyL0Limits(const CacheConfig& config);
    /// The lock that serializes merges of one key in this process, from reading the existing
    /// record through publishing the result to L0 (§7.4).
    std::mutex& mergeLockFor(const std::string& l0Key);

    /// L0 then L1, counting hits and misses only if @p countIt.
    std::optional<CachedValue>
        lookup(const Context& context, const NamespaceSpec& spec, bool countIt);

    /// The L0 value for @p l0Key. If @p l1TouchDue is given, it is set when the entry is also
    /// in L1 and its L1 recency is due for a refresh, which is then recorded as done.
    std::optional<CachedValue> l0Get(const std::string& l0Key, bool* l1TouchDue = nullptr);
    /// Stores @p value in L0. @p inL1 is true when L1 holds the entry, so L0 hits refresh it.
    /// Returns false if IF_ABSENT kept a concurrent winner.
    bool l0Put(const std::string& l0Key,
               const CachedValue& value,
               bool inL1 = false,
               PutMode mode = PutMode::REPLACE);
    void l0Erase(const std::string& l0Key);

    std::optional<CachedValue> l1Get(const Context& context, const NamespaceSpec& spec);
    CacheWrite l1Put(const Context& context,
                     const NamespaceSpec& spec,
                     hipdnn_data_sdk::utilities::cache::ConstBytes value,
                     uint16_t flags,
                     PutMode mode);
    void afterWrite(StoreState& state, uint64_t bytes);

    void count(const std::string& nameSpace, uint64_t CacheCounters::*field);
    void logOnce(const std::string& what, const std::string& message, bool warning);
    static void trace(const CacheConfig& config,
                      const char* event,
                      const NamespaceSpec& spec,
                      const Context& context);

    ConfigSource _configSource;
    PlacementResolver _placementResolver;
    StoreFactory _storeFactory;
    RootPreparer _rootPreparer;
    CacheTuning _tuning;

    std::mutex _mutex;
    std::map<std::string, std::shared_ptr<StoreState>> _stores;
    std::map<std::string, CacheCounters> _counters;
    std::set<std::string> _logged;

    // L0: values by key, least recently used at the front.
    std::list<std::string> _l0Order;
    struct L0Entry
    {
        CachedValue value;
        std::list<std::string>::iterator position;
        /// What the entry is charged against the L0 byte budget.
        uint64_t cost = 0;
        /// L1 holds the entry, and when its L1 recency was last refreshed (§8.7).
        bool inL1 = false;
        std::chrono::steady_clock::time_point lastL1Touch;
    };
    std::unordered_map<std::string, L0Entry> _l0;
    uint64_t _l0Bytes = 0;
    /// The L0 caps in force, set from each lookup's configuration. l0Put() evicts down to them,
    /// so a lowered cap applies at the next insertion.
    std::atomic<uint64_t> _l0MaxBytes;
    std::atomic<uint64_t> _l0MaxEntries;

    std::map<std::string, std::shared_ptr<InFlight>> _inFlight;
    /// Cached values seen by get() under HIPDNN_CACHE_VERIFY=1, awaiting comparison at put().
    static constexpr size_t MAX_PENDING_VERIFY = 4096;
    std::unordered_map<std::string, CachedValue> _pendingVerify;

    /// Striped by key, so merges of different keys rarely wait on each other.
    static constexpr size_t MERGE_LOCK_STRIPES = 64;
    std::array<std::mutex, MERGE_LOCK_STRIPES> _mergeLocks;
};

} // namespace hipdnn_backend::cache
