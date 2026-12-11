// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheConfig.hpp"
#include "cache/CachePlacement.hpp"
#include "cache/CacheStore.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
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
/// node-local tier (L1) according to the filesystem rules (§9.2), bounds L1 (§8.7), reads the
/// shared sources (L2) after an L1 miss and copies their hits into L1 (§8.5), and counts and
/// logs what happens (§12). Every failure is a miss; nothing here throws to a caller.
namespace hipdnn_backend::cache
{

/// Decides what a replaceable record becomes when a new value meets an existing one. Receives
/// the existing value, if a valid one exists, and the new value; returns the value to store, or
/// nothing to keep the existing one.
using RecordMergeRule = std::function<std::optional<std::vector<uint8_t>>(
    const std::optional<hipdnn_data_sdk::utilities::cache::ConstBytes>& existing,
    hipdnn_data_sdk::utilities::cache::ConstBytes incoming)>;

/// Whether a record that verified is valid for the live engines and model (§7.4).
using RecordValidator = std::function<bool(hipdnn_data_sdk::utilities::cache::ConstBytes value)>;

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
    /// For a replaceable namespace: the rule an L2 hit is copied into L1 with, so the copy never
    /// replaces a better record already there (§8.5). Empty: the copy keeps any existing entry.
    RecordMergeRule mergeRule;
    /// For a record namespace: an invalid record is a miss at its tier, and the lookup goes on
    /// to the next tier (§7.4, §8.5). Empty: every record that verifies is valid.
    RecordValidator isValid;
    /// Entries describe this node only, such as file digests keyed by inode and mtime. They are
    /// never read from, written to, published, merged, exported, imported or pre-warmed
    /// through a shared tier: the namespace's mode is capped at LOCAL (§8.5).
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
    /// Hits in a shared source (L2), each copied into L1 when L1 is usable (§8.5).
    uint64_t hitsL2 = 0;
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
    /// New entries the runtime writer stored in its shared target (§8.6).
    uint64_t writesL2 = 0;
    /// Writes to the runtime writer's target that failed; each leaves L1 and L0 as they were.
    uint64_t writeFailuresL2 = 0;
};

/// Where an L2 source came from, which is also its place in the lookup order (§11.2).
enum class L2Origin
{
    ENVIRONMENT, ///< `HIPDNN_CACHE_L2`.
    RELOCATED_ROOT, ///< The shared root L1 was moved off (§9.2).
    SITE, ///< `<install prefix>/etc/hipdnn/cache-l2.conf`.
    SHIPPED, ///< `<install prefix>/share/hipdnn/cache/<arch>/`, one per visible device arch.
};

const char* toString(L2Origin origin);

/// One L2 source as the info call reports it.
struct L2SourceInfo
{
    /// The source's URL, with any password redacted.
    std::string url;
    L2Origin origin = L2Origin::ENVIRONMENT;
    /// A store was opened for the URL and accepted as an L2 source.
    bool opened = false;
    /// Why it was not, when it was not.
    std::string refusal;
};

/// Where the cache is and how full it is, for the info call (§11.2).
struct CacheInfo
{
    bool persistenceDisabled = false;
    std::filesystem::path configuredRoot;
    std::optional<std::filesystem::path> l1Root;
    bool relocated = false;
    bool codeAllowed = true;
    std::string placementSummary;
    std::vector<std::string> placementWarnings;
    uint64_t maxBytes = 0;
    uint64_t maxEntries = 0;
    std::optional<StoreUsage> usage;
    /// The L2 sources in lookup order (§8.5, §11.2).
    std::vector<L2SourceInfo> l2Sources;
    /// The runtime writer mode in effect (§8.6).
    L2WriterMode l2Writer = L2WriterMode::OFF;
    /// Where the runtime writer writes, redacted; empty if it does not.
    std::string l2WriterTarget;
    /// Why a writer mode other than OFF writes nothing, when it does not.
    std::string l2WriterRefusal;
    std::map<std::string, CacheCounters> counters;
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

/// Produces a value on a miss, or nothing if it cannot (the failure is not cached).
using ValueProducer = std::function<std::optional<std::vector<uint8_t>>()>;

/// The core's process-memory limits and its L1 bookkeeping intervals. The defaults are the
/// limits of §8.7; tests inject smaller ones and a clock they control.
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
    /// Checks a relocated L1 directory before reads that precede the first write (§9.2).
    std::function<DirectoryState(const std::filesystem::path&)> relocatedRootChecker
        = checkRelocatedDirectory;
};

/// What a maintenance call did (RFC 0026 §8.6, §11.2).
struct MaintenanceReport
{
    /// Entries written to the destination.
    uint64_t added = 0;
    /// Entries the destination already held with the same bytes, or whose record the
    /// destination kept under the merge rule.
    uint64_t skipped = 0;
    /// Write-once entries the destination holds with different bytes; the destination's are
    /// kept.
    uint64_t conflicts = 0;
    /// Entries that could not be read, verified or written.
    uint64_t failed = 0;
    /// Entries and bytes prune removed.
    uint64_t removedEntries = 0;
    uint64_t removedBytes = 0;
};

enum class MaintenanceStatus
{
    OK,
    /// A URL no store handles, a missing or damaged package, or arguments that name nothing.
    BAD_ARGUMENT,
    /// A store that cannot do what the call needs: missing, not enumerable or not writable.
    UNAVAILABLE,
};

/// The outcome of a maintenance call; @p message says why it was not OK.
struct MaintenanceResult
{
    MaintenanceStatus status = MaintenanceStatus::OK;
    std::string message;
};

/// Opens the store for an L2 source URL (§8.5): `file://` (or a bare path) is the per-entry file
/// store, and `postgresql://` the PostgreSQL store in builds with it, behind a back-off (C9).
/// Read-only unless @p writable, which only the runtime writer's target is (§8.6). Returns
/// nothing for any other URL. Opening reads and creates nothing.
std::unique_ptr<ICacheStore> openSharedSource(const std::string& url, bool writable);

/// The namespaces the core itself keeps, which every process knows whether or not it used them,
/// so maintenance honours their localOnly in a process that never registered them (§8.6).
const std::vector<NamespaceSpec>& coreNamespaces();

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
    /// Opens the store for an L2 source URL (§8.5), writable only for the runtime writer's
    /// target (§8.6); nothing if no store handles the URL.
    using SourceFactory
        = std::function<std::unique_ptr<ICacheStore>(const std::string& url, bool writable)>;

    /// The process-wide cache, configured from the environment. Never destroyed, so it stays
    /// usable from other static destructors and plugin teardown at exit.
    static UnifiedCache& instance();

    /// A cache with injected configuration, placement and stores, for tests.
    UnifiedCache(ConfigSource configSource,
                 PlacementResolver placementResolver,
                 StoreFactory storeFactory,
                 RootPreparer rootPreparer,
                 SourceFactory sourceFactory,
                 CacheTuning tuning = {});

    UnifiedCache(const UnifiedCache&) = delete;
    UnifiedCache& operator=(const UnifiedCache&) = delete;

    /// Looks @p key up in @p spec's namespace: L0, then L1, then each L2 source in order for a
    /// namespace in mode FULL (§8.5).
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

    /// Removes the entry from L0 and L1.
    void remove(const NamespaceSpec& spec, hipdnn_data_sdk::utilities::cache::ConstBytes key);

    /// Returns the cached value, or runs @p producer once per key in this process, caches its
    /// value and returns it (§8.5). Concurrent callers for the same key wait for the first. In
    /// verification mode the producer always runs and a differing cached value is counted and
    /// logged (§12). Returns nothing only if the producer fails.
    std::shared_ptr<const std::vector<uint8_t>>
        getOrCreate(const NamespaceSpec& spec,
                    hipdnn_data_sdk::utilities::cache::ConstBytes key,
                    const ValueProducer& producer);

    /// Where the cache is and what it holds.
    CacheInfo info();

    /// Empties L0 and the current L1. Never touches a shared tier (§11.2).
    bool clear();

    /// The counters for @p nameSpace.
    CacheCounters counters(std::string_view nameSpace);

    /// Records how a namespace is kept, so publish, merge and import apply its merge rule, and an
    /// empty namespace list includes it (§8.6). Consumers call it once per namespace.
    void registerNamespace(const NamespaceSpec& spec);

    // Maintenance calls (§8.6, §11.2). Stores are named by URL as in HIPDNN_CACHE_L2. An empty
    // namespace list means every registered namespace and every namespace this process used.
    // Every entry is verified before it is copied; an immutable entry the destination holds is
    // kept, a record goes through the namespace's merge rule (last writer wins without one),
    // and an entry whose bytes the destination already holds is not rewritten. Local-only
    // namespaces (registered, or the core's own) are never copied, and count as nothing (§8.5).

    /// Copies @p source (empty: this process's L1) into @p destination (empty: the relocated
    /// root, the default publish target of §9.2). With @p usedOnly, only entries this process
    /// read or wrote.
    MaintenanceResult publish(const std::string& source,
                              const std::string& destination,
                              const std::vector<std::string>& nameSpaces,
                              bool usedOnly,
                              MaintenanceReport& report);

    /// Publishes each of @p sources, in order, into @p destination: the merge of per-node
    /// staging directories into one L2 (§8.6).
    MaintenanceResult mergeSources(const std::vector<std::string>& sources,
                                   const std::string& destination,
                                   const std::vector<std::string>& nameSpaces,
                                   MaintenanceReport& report);

    /// Copies @p source (empty: every L2 source, in lookup order) into this node's L1, then
    /// prunes L1 to its caps. Only namespaces whose mode keeps L1, and no code where L1 may not
    /// hold it (§9.3).
    MaintenanceResult prewarm(const std::string& source,
                              const std::vector<std::string>& nameSpaces,
                              MaintenanceReport& report);

    /// Writes the entries of @p source (empty: this process's L1) to the package file @p package,
    /// replacing it as a whole. @p stamps (`name=value` lines) go into its header.
    MaintenanceResult exportPackage(const std::string& source,
                                    const std::filesystem::path& package,
                                    const std::vector<std::string>& nameSpaces,
                                    const std::string& stamps,
                                    MaintenanceReport& report);

    /// Verifies every entry of @p package, then copies them into @p destination (empty: as for
    /// publish). A damaged package adds nothing; importing it again changes nothing.
    MaintenanceResult importPackage(const std::filesystem::path& package,
                                    const std::string& destination,
                                    MaintenanceReport& report);

    /// Prunes @p store (empty: this process's L1) to @p maxBytes and @p maxEntries, rotating
    /// entries first and pinned ones only beyond a quarter of each (§8.7). Zero takes L1's cap.
    MaintenanceResult prune(const std::string& store,
                            uint64_t maxBytes,
                            uint64_t maxEntries,
                            MaintenanceReport& report);

private:
    struct StoreState;
    struct InFlight;
    struct SharedSource;
    struct OpenedStore;

    /// Whether @p nameSpace is local-only, as a core namespace or as registered (§8.5).
    bool isLocalOnly(const std::string& nameSpace) const;

    /// One L2 source in a lookup, with whether code namespaces may read it (§9.3).
    struct SourceSlot
    {
        std::shared_ptr<SharedSource> source;
        L2Origin origin = L2Origin::ENVIRONMENT;
        bool codeAllowed = true;
    };

    /// Where the runtime writer writes, or why it does not (§8.6).
    struct WriterTarget
    {
        ICacheStore* store = nullptr;
        std::string url;
        bool codeAllowed = true;
        std::string refusal;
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
    static bool l1Usable(const Context& context, const NamespaceSpec& spec);
    bool prepareForWrite(const std::shared_ptr<StoreState>& state);
    bool writableNow(StoreState& state);
    static uint64_t entryLimit(const NamespaceSpec& spec);
    /// Sets the caps of @p state from @p config, under the state's mutex (§8.7, §11.2).
    static void applyLimits(StoreState& state, const CacheConfig& config);
    /// The lock that serializes merges of one key in this process, from reading the existing
    /// record through publishing the result to L0 (§7.4).
    std::mutex& mergeLockFor(const std::string& l0Key);

    /// L0, L1, then L2, counting hits and misses only if @p countIt.
    std::optional<CachedValue>
        lookup(const Context& context, const NamespaceSpec& spec, bool countIt);

    /// The L0 value for @p l0Key. If @p l1TouchDue is given, it is set when the entry is also
    /// in L1 and its L1 recency is due for a refresh, which is then recorded as done.
    std::optional<CachedValue> l0Get(const std::string& l0Key, bool* l1TouchDue = nullptr);
    /// Stores @p value in L0. @p inL1 is true when L1 holds the entry, so L0 hits refresh it.
    void l0Put(const std::string& l0Key, const CachedValue& value, bool inL1 = false);
    /// Records that L1 now holds the entry for @p l0Key and was just written or touched.
    void l0MarkInL1(const std::string& l0Key);
    void l0Erase(const std::string& l0Key);

    std::optional<CachedValue> l1Get(const Context& context, const NamespaceSpec& spec);
    CacheWrite l1Put(const Context& context,
                     const NamespaceSpec& spec,
                     hipdnn_data_sdk::utilities::cache::ConstBytes value,
                     uint16_t flags,
                     PutMode mode);
    /// Merges @p value into L1 (or L0 alone when L1 cannot be written) through @p rule. The
    /// caller holds mergeLockFor(context.l0Key).
    CacheWrite mergeLocked(const Context& context,
                           const NamespaceSpec& spec,
                           hipdnn_data_sdk::utilities::cache::ConstBytes value,
                           const RecordMergeRule& rule);

    /// The L2 sources for @p config and @p state, in lookup order, without duplicates (§11.2).
    std::vector<SourceSlot> sourcesFor(const CacheConfig& config, const StoreState& state);
    /// The L2 source for @p url: its read-only store, or with @p writer its writable one.
    std::shared_ptr<SharedSource> sharedSource(const std::string& url, bool writer);
    /// The source's store, opened on first use; nothing if it cannot be used as L2.
    ICacheStore* openSource(SharedSource& source);
    /// The source's writable store, opened on first use, and with @p prepare its root created
    /// on first use; nothing if it cannot take writes. @p allowSymlink as for RootPreparer.
    ICacheStore* openWriter(SharedSource& source, bool allowSymlink, bool prepare);
    /// The first writable source in HIPDNN_CACHE_L2, else the relocated root (§8.6). Without
    /// @p prepare nothing is created, for the info call.
    WriterTarget writerTarget(const CacheConfig& config, const StoreState& state, bool prepare);
    /// Writes a new entry to the runtime writer's target, if this process is a writer: write-once
    /// entries if absent, records through @p rule when there is one, else replacing.
    void l2Write(const Context& context,
                 const NamespaceSpec& spec,
                 hipdnn_data_sdk::utilities::cache::ConstBytes value,
                 uint16_t flags,
                 const RecordMergeRule* rule);
    /// The first entry in an L2 source that verifies and is valid (§8.5).
    std::optional<CachedValue> l2Get(const Context& context, const NamespaceSpec& spec);
    /// Copies an L2 hit into L1 when @p toL1, and into L0. Returns the value now cached, which
    /// is a better record already in L1 if the merge rule kept it.
    CachedValue promote(const Context& context,
                        const NamespaceSpec& spec,
                        const CachedValue& value,
                        bool toL1);
    void afterWrite(StoreState& state, uint64_t bytes);

    /// Opens @p url for a maintenance call: as a source (empty: this process's L1), or with
    /// @p writable as a destination (empty: the relocated root), creating a missing file root.
    MaintenanceResult openForMaintenance(const CacheConfig& config,
                                         const std::string& url,
                                         bool writable,
                                         OpenedStore& out);
    /// The namespaces a maintenance call covers: @p requested, or with none, every registered
    /// and used namespace.
    std::vector<std::string> maintenanceNamespaces(const std::vector<std::string>& requested);
    /// Copies every verified entry of @p nameSpaces in @p from into @p to, under the rules of
    /// publish (§8.6). @p accept filters namespaces; with @p usedOnly only used entries go.
    void copyEntries(ICacheStore& from,
                     ICacheStore& to,
                     const std::vector<std::string>& nameSpaces,
                     bool usedOnly,
                     const std::function<bool(const std::string&)>& accept,
                     MaintenanceReport& report);
    /// Copies one verified framed entry into @p to.
    void copyEntry(ICacheStore& to,
                   const std::vector<uint8_t>& framed,
                   const Sha256Digest& digest,
                   MaintenanceReport& report);
    /// Notes that this process read or wrote the entry, for publish of used entries only.
    void markUsed(const std::string& nameSpace, const Sha256Digest& digest);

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
    SourceFactory _sourceFactory;
    CacheTuning _tuning;

    mutable std::mutex _mutex;
    std::map<std::string, std::shared_ptr<StoreState>> _stores;
    /// L2 sources by URL, shared by every configuration that names them.
    std::map<std::string, std::shared_ptr<SharedSource>> _sources;
    /// The runtime writer's writable stores, by URL.
    std::map<std::string, std::shared_ptr<SharedSource>> _writers;
    /// Namespaces consumers registered, by name.
    std::map<std::string, NamespaceSpec> _namespaces;
    /// Entries this process read from or wrote to L1 or L2.
    std::set<std::pair<std::string, Sha256Digest>> _used;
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

    std::map<std::string, std::shared_ptr<InFlight>> _inFlight;
    /// Cached values seen by get() under HIPDNN_CACHE_VERIFY=1, awaiting comparison at put().
    static constexpr size_t MAX_PENDING_VERIFY = 4096;
    std::unordered_map<std::string, CachedValue> _pendingVerify;

    /// Striped by key, so merges of different keys rarely wait on each other.
    static constexpr size_t MERGE_LOCK_STRIPES = 64;
    std::array<std::mutex, MERGE_LOCK_STRIPES> _mergeLocks;
};

} // namespace hipdnn_backend::cache
