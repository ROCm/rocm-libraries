// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "../TestPluginConstants.hpp"
#include "PlatformUtils.hpp"
#include "cache/BackoffCacheStore.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/MemoryCacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#endif

/// @file TestUnifiedCache.cpp
/// @brief RFC 0026 §8, §12: the core's tiers, framing, write rules, limits and failure handling,
/// against the in-memory reference store so each case controls exactly what L1 holds.
namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_NEGATIVE;
using hipdnn_data_sdk::utilities::cache::ConstBytes;

/// How a SharedStore misbehaves, to exercise the core's fallbacks.
struct StoreFaults
{
    /// Every operation fails.
    bool failEverything = false;
    /// The store reports no atomic merge and refuses merge().
    bool noAtomicMerge = false;
    /// put() in IF_ABSENT mode is unsupported, as on a medium without hard links.
    bool noIfAbsent = false;
    /// get() fails while other operations work.
    bool failGets = false;
    /// prune() fails.
    bool failPrune = false;
    /// get() reports TIMEOUT, as an unreachable server does.
    bool timeoutGets = false;
    /// The store does not claim shared_read_safe, so it may not be an L2 source (§9.2).
    bool notSharedReadSafe = false;
    /// The store claims shared_write_safe, as a networked store does.
    bool sharedWriteSafe = false;
    /// The store is read-only: it says so and refuses writes (C6).
    bool readOnly = false;
    /// The store cannot list its entries.
    bool notEnumerable = false;
};

/// Forwards to a shared store, so two caches (two "processes") can share one L1, and records
/// which operations the core used.
class SharedStore final : public ICacheStore
{
public:
    SharedStore(std::shared_ptr<ICacheStore> inner, StoreFaults faults)
        : _inner(std::move(inner))
        , _faults(faults)
    {
    }

    std::string describe() const override
    {
        return "shared test store";
    }
    StoreCapabilities capabilities() const override
    {
        auto capabilities = _inner->capabilities();
        capabilities.atomicMerge = capabilities.atomicMerge && !_faults.noAtomicMerge;
        // Stands in for a persistent store that other nodes may read.
        capabilities.persistent = true;
        capabilities.sharedReadSafe = !_faults.notSharedReadSafe;
        capabilities.sharedWriteSafe = _faults.sharedWriteSafe;
        capabilities.writable = capabilities.writable && !_faults.readOnly;
        capabilities.enumerable = capabilities.enumerable && !_faults.notEnumerable;
        return capabilities;
    }
    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
    {
        ++gets;
        if(_faults.timeoutGets)
        {
            return StoreStatus::TIMEOUT;
        }
        if(_faults.failEverything || _faults.failGets)
        {
            return StoreStatus::FAILED;
        }
        const auto status = _inner->get(address, out);
        if(status == StoreStatus::MISS && onMiss)
        {
            // Runs once, as another process writing between this read and the next.
            const auto action = std::move(onMiss);
            onMiss = nullptr;
            action();
        }
        return status;
    }
    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
    {
        ++puts;
        if(_faults.noIfAbsent && mode == PutMode::IF_ABSENT)
        {
            return StoreStatus::UNSUPPORTED;
        }
        if(_faults.readOnly)
        {
            return StoreStatus::READ_ONLY;
        }
        return _faults.failEverything ? StoreStatus::FAILED : _inner->put(address, framed, mode);
    }
    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
    {
        ++merges;
        if(_faults.noAtomicMerge)
        {
            return StoreStatus::UNSUPPORTED;
        }
        return _faults.failEverything ? StoreStatus::FAILED : _inner->merge(address, resolve);
    }
    StoreStatus remove(const CacheAddress& address) override
    {
        ++removes;
        return _faults.failEverything ? StoreStatus::FAILED : _inner->remove(address);
    }
    void touch(const CacheAddress& address) override
    {
        ++touches;
        _inner->touch(address);
    }
    StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override
    {
        return _inner->enumerate(nameSpace, out);
    }
    StoreStatus usage(StoreUsage& out) override
    {
        ++usages;
        return _faults.failEverything ? StoreStatus::FAILED : _inner->usage(out);
    }
    StoreStatus prune(const PruneTarget& target, PruneResult& result) override
    {
        ++prunes;
        {
            const std::lock_guard<std::mutex> lock(_targetMutex);
            _lastPruneTarget = target;
        }
        return _faults.failEverything || _faults.failPrune ? StoreStatus::FAILED
                                                           : _inner->prune(target, result);
    }
    StoreStatus clear() override
    {
        return _inner->clear();
    }

    PruneTarget lastPruneTarget()
    {
        const std::lock_guard<std::mutex> lock(_targetMutex);
        return _lastPruneTarget;
    }

    std::atomic<int> gets{0};
    std::atomic<int> puts{0};
    std::atomic<int> merges{0};
    std::atomic<int> removes{0};
    std::atomic<int> prunes{0};
    std::atomic<int> touches{0};
    std::atomic<int> usages{0};
    /// Called once on the next get() that misses.
    std::function<void()> onMiss;

private:
    std::shared_ptr<ICacheStore> _inner;
    StoreFaults _faults;
    std::mutex _targetMutex;
    PruneTarget _lastPruneTarget;
};

struct Harness
{
    CacheConfig config;
    Placement placement;
    DirectoryState rootState = DirectoryState::DIRECTORY;
    DirectoryState relocatedReadState = DirectoryState::DIRECTORY;
    StoreFaults faults;
    std::shared_ptr<ICacheStore> l1 = std::make_shared<MemoryCacheStore>();
    SharedStore* lastStore = nullptr;
    /// The cache's clock; tests advance it instead of sleeping.
    std::chrono::steady_clock::time_point now;
    CacheTuning tuning;
    /// The `relocated` argument of each root preparation; merges may prepare concurrently.
    std::mutex preparedMutex;
    std::vector<bool> preparedRelocated;
    /// L2 sources by URL; a URL not listed here has no store.
    std::map<std::string, std::shared_ptr<ICacheStore>> sources;
    std::map<std::string, StoreFaults> sourceFaults;
    /// Wraps a source's test store, for example in a BackoffCacheStore.
    std::function<std::unique_ptr<ICacheStore>(std::unique_ptr<ICacheStore>)> wrapSource;
    std::map<std::string, SharedStore*> lastSources;
    /// The runtime writer's writable instances, by URL.
    std::map<std::string, SharedStore*> lastWriters;
    /// When set, opens L2 sources instead of the test stores above.
    UnifiedCache::SourceFactory realSources;
    /// What preparing a root finds, by path; rootState for any other path.
    std::map<std::string, DirectoryState> rootStates;
    /// The roots prepared for writing, in order.
    std::vector<std::string> preparedRoots;

    Harness()
    {
        config.root = "/test/root";
        placement.l1Root = config.root;
        placement.summary = "test placement";
        tuning.clock = [this] { return now; };
        tuning.relocatedRootChecker
            = [this](const std::filesystem::path&) { return relocatedReadState; };
    }

    std::unique_ptr<UnifiedCache> makeCache()
    {
        return std::make_unique<UnifiedCache>(
            [this] { return config; },
            [this](const CacheConfig&) { return placement; },
            [this](const Placement&) {
                auto store = std::make_unique<SharedStore>(l1, faults);
                lastStore = store.get();
                return std::unique_ptr<ICacheStore>(std::move(store));
            },
            [this](const std::filesystem::path& root, bool, bool relocated) {
                const std::lock_guard<std::mutex> lock(preparedMutex);
                preparedRelocated.push_back(relocated);
                preparedRoots.push_back(root.u8string());
                const auto found = rootStates.find(root.u8string());
                return found == rootStates.end() ? rootState : found->second;
            },
            [this](const std::string& url, bool writable) -> std::unique_ptr<ICacheStore> {
                if(realSources)
                {
                    return realSources(url, writable);
                }
                const auto found = sources.find(url);
                if(found == sources.end())
                {
                    return nullptr;
                }
                auto store = std::make_unique<SharedStore>(found->second, sourceFaults[url]);
                (writable ? lastWriters : lastSources)[url] = store.get();
                std::unique_ptr<ICacheStore> result = std::move(store);
                return wrapSource ? wrapSource(std::move(result)) : std::move(result);
            },
            tuning);
    }

    /// Adds an empty L2 source at @p url, in HIPDNN_CACHE_L2 order.
    std::shared_ptr<ICacheStore> addSource(const std::string& url)
    {
        auto store = std::make_shared<MemoryCacheStore>(url);
        sources[url] = store;
        config.l2Sources.push_back(url);
        return store;
    }
};

NamespaceSpec codeSpec()
{
    NamespaceSpec spec;
    spec.name = "plugins/test/code";
    spec.code = true;
    return spec;
}

NamespaceSpec recordSpec()
{
    NamespaceSpec spec;
    spec.name = "selection";
    spec.pinned = true;
    spec.replaceable = true;
    return spec;
}

/// A registered namespace whose entries describe this node only (§8.5).
NamespaceSpec localOnlySpec()
{
    NamespaceSpec spec;
    spec.name = "plugins/test/local";
    spec.localOnly = true;
    return spec;
}

std::vector<uint8_t> bytesOf(const std::string& text)
{
    return {text.begin(), text.end()};
}

std::shared_ptr<const std::vector<uint8_t>> bytesOfShared(const std::string& text)
{
    return std::make_shared<const std::vector<uint8_t>>(bytesOf(text));
}

std::string textOf(const std::optional<CachedValue>& value)
{
    if(!value || !value->bytes)
    {
        return "<miss>";
    }
    return {value->bytes->begin(), value->bytes->end()};
}

const std::vector<uint8_t> KEY = bytesOf("key");

TEST(TestUnifiedCache, AnotherProcessHitsTheNodeLocalTier)
{
    Harness harness;
    auto writer = harness.makeCache();
    EXPECT_EQ(writer->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);

    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL1, 1U);

    // The second lookup is served from process memory.
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL0, 1U);
}

TEST(TestUnifiedCache, AMissIsCountedAndCreatesNothing)
{
    Harness harness;
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(cache->counters("plugins/test/code").misses, 1U);
    EXPECT_EQ(harness.lastStore->puts.load(), 0);
}

TEST(TestUnifiedCache, ADamagedEntryIsAMissAndIsRemoved)
{
    Harness harness;
    harness.makeCache()->put(codeSpec(), KEY, bytesOf("code object"));

    // Flip one byte of the only entry in L1.
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(harness.l1->enumerate("plugins/test/code", digests), StoreStatus::OK);
    ASSERT_EQ(digests.size(), 1U);
    const CacheAddress address{"plugins/test/code", digests.front(), false};
    std::vector<uint8_t> framed;
    ASSERT_EQ(harness.l1->get(address, framed), StoreStatus::OK);
    framed[framed.size() / 2] ^= 0x40U;
    ASSERT_EQ(harness.l1->put(address, framed, PutMode::REPLACE), StoreStatus::OK);

    auto reader = harness.makeCache();
    EXPECT_FALSE(reader->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(reader->counters("plugins/test/code").badEntries, 1U);
    std::vector<uint8_t> after;
    EXPECT_EQ(harness.l1->get(address, after), StoreStatus::MISS) << "the bad entry was kept";

    // The next write replaces it.
    EXPECT_EQ(reader->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
}

TEST(TestUnifiedCache, AnEntryUnderAnotherKeyIsAMissEvenAtTheSameAddress)
{
    Harness harness;
    harness.makeCache()->put(codeSpec(), KEY, bytesOf("value for key"));

    // Plant the entry at the address another key maps to, as a digest collision would.
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(harness.l1->enumerate("plugins/test/code", digests), StoreStatus::OK);
    std::vector<uint8_t> framed;
    ASSERT_EQ(harness.l1->get({"plugins/test/code", digests.front(), false}, framed),
              StoreStatus::OK);
    const auto otherKey = bytesOf("other key");
    const auto otherDigest
        = hipdnn_data_sdk::utilities::cache::cacheEntryDigest("plugins/test/code", 1, otherKey);
    ASSERT_EQ(harness.l1->put({"plugins/test/code", otherDigest, false}, framed, PutMode::REPLACE),
              StoreStatus::OK);

    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), otherKey).has_value());
}

TEST(TestUnifiedCache, WriteOnceEntriesKeepTheFirstValue)
{
    Harness harness;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("first")), CacheWrite::STORED);
    EXPECT_EQ(harness.makeCache()->put(codeSpec(), KEY, bytesOf("second")),
              CacheWrite::KEPT_EXISTING);
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), KEY)), "first");
}

TEST(TestUnifiedCache, ReplaceableRecordsTakeTheLastWrite)
{
    Harness harness;
    harness.makeCache()->put(recordSpec(), KEY, bytesOf("first"));
    harness.makeCache()->put(recordSpec(), KEY, bytesOf("second"));
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "second");
}

TEST(TestUnifiedCache, MergeAppliesTheRuleToTheStoredRecord)
{
    Harness harness;
    // Keep the longer record: a stand-in for "a wider sweep wins".
    const RecordMergeRule longerWins
        = [](const std::optional<ConstBytes>& existing,
             ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        if(existing && existing->size >= incoming.size)
        {
            return std::nullopt;
        }
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };

    EXPECT_EQ(harness.makeCache()->merge(recordSpec(), KEY, bytesOf("wider sweep"), longerWins),
              CacheWrite::STORED);
    EXPECT_EQ(harness.makeCache()->merge(recordSpec(), KEY, bytesOf("narrow"), longerWins),
              CacheWrite::KEPT_EXISTING);
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "wider sweep");
}

TEST(TestUnifiedCache, MergeTreatsADamagedRecordAsAbsent)
{
    Harness harness;
    harness.makeCache()->put(recordSpec(), KEY, bytesOf("old record"));
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(harness.l1->enumerate("selection", digests), StoreStatus::OK);
    const CacheAddress address{"selection", digests.front(), true};
    ASSERT_EQ(harness.l1->put(address, bytesOf("garbage"), PutMode::REPLACE), StoreStatus::OK);

    bool sawExisting = true;
    harness.makeCache()->merge(recordSpec(),
                               KEY,
                               bytesOf("new record"),
                               [&](const std::optional<ConstBytes>& existing, ConstBytes incoming) {
                                   sawExisting = existing.has_value();
                                   return std::optional<std::vector<uint8_t>>(std::vector<uint8_t>(
                                       incoming.data, incoming.data + incoming.size));
                               });
    EXPECT_FALSE(sawExisting);
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "new record");
}

TEST(TestUnifiedCache, NamespaceModesLimitTheTiers)
{
    Harness harness;
    harness.config.namespaceModes = {{"plugins/*/code", NamespaceMode::MEMORY}};
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "v");
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value()) << "reached L1";

    harness.config.namespaceModes = {{"plugins/test/code", NamespaceMode::OFF}};
    auto off = harness.makeCache();
    EXPECT_EQ(off->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::SKIPPED);
    EXPECT_FALSE(off->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, DisabledPersistenceKeepsValuesInMemoryOnly)
{
    Harness harness;
    harness.config.persistenceDisabled = true;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "v");
    EXPECT_EQ(harness.lastStore->puts.load(), 0);
}

TEST(TestUnifiedCache, CodeIsNotPersistedWhenPlacementDisallowsIt)
{
    Harness harness;
    harness.placement.codeAllowed = false;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code")), CacheWrite::MEMORY_ONLY);
    // Under secure execution records still persist: they are checked on read (§9.3).
    EXPECT_EQ(cache->put(recordSpec(), KEY, bytesOf("record")), CacheWrite::STORED);
}

TEST(TestUnifiedCache, NoL1RootMeansMemoryOnly)
{
    Harness harness;
    harness.placement.l1Root.reset();
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "v");
}

TEST(TestUnifiedCache, ARootThatCannotBeCreatedIsNotWritten)
{
    Harness harness;
    harness.rootState = DirectoryState::NOT_A_DIRECTORY;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(recordSpec(), KEY, bytesOf("v")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(cache->put(recordSpec(), bytesOf("k2"), bytesOf("v")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(harness.lastStore->puts.load(), 0);
    EXPECT_EQ(textOf(cache->get(recordSpec(), KEY)), "v") << "the value stays in process memory";
}

TEST(TestUnifiedCache, OversizeValuesAreNotStored)
{
    Harness harness;
    auto spec = codeSpec();
    spec.maxEntryBytes = 4;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(spec, KEY, bytesOf("too large")), CacheWrite::SKIPPED);
    EXPECT_EQ(cache->counters(spec.name).oversize, 1U);
    EXPECT_FALSE(cache->get(spec, KEY).has_value());
}

TEST(TestUnifiedCache, AFailingStoreIsAMissAndNeverThrows)
{
    Harness harness;
    harness.faults.failEverything = true;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::FAILED);
    EXPECT_EQ(cache->counters("plugins/test/code").writeFailures, 1U);
    // L0 still serves this process.
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "v");
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, TheSaltSeparatesCaches)
{
    Harness harness;
    harness.config.salt = "experiment-a";
    harness.makeCache()->put(codeSpec(), KEY, bytesOf("a"));
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), KEY)), "a");

    harness.config.salt = "experiment-b";
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, ProcessMemoryIsNotSharedAcrossRoots)
{
    Harness harness;
    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("in root one"));
    harness.config.root = "/test/other-root";
    harness.l1 = std::make_shared<MemoryCacheStore>();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, L1IsPrunedToItsCaps)
{
    Harness harness;
    harness.config.maxEntries = 3;
    auto cache = harness.makeCache();
    for(int i = 0; i < 6; ++i)
    {
        const auto key = bytesOf("key" + std::to_string(i));
        cache->put(codeSpec(), key, bytesOf("value"));
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 3U);
}

TEST(TestUnifiedCache, GetOrCreateProducesOncePerKeyAcrossThreads)
{
    Harness harness;
    auto cache = harness.makeCache();
    constexpr int THREADS = 8;
    std::atomic<int> calls{0};
    // Every caller counts its miss before it registers as a waiter, so once all misses are in,
    // each caller is waiting on this production or will find its result in process memory. A
    // cache without single-flight would have called the producer once per miss.
    const ValueProducer producer = [&] {
        ++calls;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while(cache->counters("plugins/test/code").misses < static_cast<uint64_t>(THREADS)
              && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        return std::optional<std::vector<uint8_t>>(bytesOf("compiled"));
    };

    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> results(THREADS);
    for(auto& result : results)
    {
        threads.emplace_back([&cache, &producer, slot = &result] {
            *slot = cache->getOrCreate(codeSpec(), KEY, producer);
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
    EXPECT_EQ(calls.load(), 1);
    for(const auto& result : results)
    {
        ASSERT_NE(result, nullptr);
        EXPECT_EQ(*result, bytesOf("compiled"));
    }
}

TEST(TestUnifiedCache, OneProductionCountsOneMiss)
{
    Harness harness;
    auto cache = harness.makeCache();
    cache->getOrCreate(
        codeSpec(), KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("v")); });
    const auto counters = cache->counters("plugins/test/code");
    EXPECT_EQ(counters.misses, 1U);
    EXPECT_EQ(counters.produced, 1U);
}

TEST(TestUnifiedCache, AThrowingProducerReleasesWaitersAndIsNotCached)
{
    Harness harness;
    auto cache = harness.makeCache();
    std::atomic<bool> leaderRunning{false};
    const ValueProducer throwing = [&]() -> std::optional<std::vector<uint8_t>> {
        leaderRunning = true;
        // Wait until the follower has missed, so it waits on this production.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while(cache->counters("plugins/test/code").misses < 2
              && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        throw 42; // Not a std::exception.
    };

    std::shared_ptr<const std::vector<uint8_t>> leaderResult = bytesOfShared("unset");
    std::thread leader([&] { leaderResult = cache->getOrCreate(codeSpec(), KEY, throwing); });
    while(!leaderRunning.load())
    {
        std::this_thread::yield();
    }
    const auto followerResult = cache->getOrCreate(
        codeSpec(), KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("follower")); });
    leader.join();

    EXPECT_EQ(leaderResult, nullptr);
    ASSERT_NE(followerResult, nullptr);
    EXPECT_EQ(*followerResult, bytesOf("follower"));
    // The failed production left no slot behind: the same key is produced again.
    cache->remove(codeSpec(), KEY);
    const auto again = cache->getOrCreate(
        codeSpec(), KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("again")); });
    ASSERT_NE(again, nullptr);
    EXPECT_EQ(*again, bytesOf("again"));
}

TEST(TestUnifiedCache, AThrowingMergeRuleIsAFailedWrite)
{
    Harness harness;
    auto cache = harness.makeCache();
    const RecordMergeRule throwing
        = [](const std::optional<ConstBytes>&, ConstBytes) -> std::optional<std::vector<uint8_t>> {
        throw 7;
    };
    EXPECT_EQ(cache->merge(recordSpec(), KEY, bytesOf("v"), throwing), CacheWrite::FAILED);
}

TEST(TestUnifiedCache, MergeWithoutAtomicStoreSupportStillAppliesTheRule)
{
    Harness harness;
    harness.faults.noAtomicMerge = true;
    const RecordMergeRule longerWins
        = [](const std::optional<ConstBytes>& existing,
             ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        if(existing && existing->size >= incoming.size)
        {
            return std::nullopt;
        }
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };
    EXPECT_EQ(harness.makeCache()->merge(recordSpec(), KEY, bytesOf("wider sweep"), longerWins),
              CacheWrite::STORED);
    EXPECT_EQ(harness.makeCache()->merge(recordSpec(), KEY, bytesOf("narrow"), longerWins),
              CacheWrite::KEPT_EXISTING);
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "wider sweep");
}

TEST(TestUnifiedCache, MergeNeverOverwritesARecordItCouldNotRead)
{
    Harness harness;
    harness.makeCache()->put(recordSpec(), KEY, bytesOf("wider sweep"));
    harness.faults.noAtomicMerge = true;
    harness.faults.failGets = true;
    const RecordMergeRule takeIncoming = [](const std::optional<ConstBytes>&, ConstBytes incoming) {
        return std::optional<std::vector<uint8_t>>(
            std::vector<uint8_t>(incoming.data, incoming.data + incoming.size));
    };
    EXPECT_EQ(harness.makeCache()->merge(recordSpec(), KEY, bytesOf("narrow"), takeIncoming),
              CacheWrite::FAILED);
    harness.faults = {};
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "wider sweep");
}

TEST(TestUnifiedCache, WriteOnceEntriesFallBackToReplacingWhereKeepIfAbsentIsUnsupported)
{
    Harness harness;
    harness.faults.noIfAbsent = true;
    EXPECT_EQ(harness.makeCache()->put(codeSpec(), KEY, bytesOf("code")), CacheWrite::STORED);
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), KEY)), "code");
}

TEST(TestUnifiedCache, PruningLeavesHeadroomInsteadOfRunningOnEveryWrite)
{
    Harness harness;
    harness.config.maxEntries = 100;
    auto cache = harness.makeCache();
    for(int i = 0; i < 300; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 100U);
    // Each prune frees a tenth of the cap, so 200 extra writes need about 20 prunes, not 200.
    EXPECT_LE(harness.lastStore->prunes.load(), 25);
}

TEST(TestUnifiedCache, AFailingPruneIsNotRetriedOnEveryWrite)
{
    Harness harness;
    harness.config.maxEntries = 4;
    harness.faults.failPrune = true;
    auto cache = harness.makeCache();
    for(int i = 0; i < 100; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    EXPECT_EQ(harness.lastStore->prunes.load(), 1);
}

TEST(TestUnifiedCache, SmallCapsStillKeepPinnedRecords)
{
    Harness harness;
    harness.config.maxEntries = 8;
    auto cache = harness.makeCache();
    cache->put(recordSpec(), KEY, bytesOf("selection record"));
    for(int i = 0; i < 20; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    EXPECT_EQ(textOf(harness.makeCache()->get(recordSpec(), KEY)), "selection record");
}

TEST(TestUnifiedCache, TheWholePinnedReserveSurvivesPruning)
{
    // A cap of 8 reserves 2 entries for pinned records (§8.7); both stay while rotating writes
    // force pruning, even though the prune target is below the cap.
    Harness harness;
    harness.config.maxEntries = 8;
    auto cache = harness.makeCache();
    cache->put(recordSpec(), bytesOf("graph A"), bytesOf("record A"));
    cache->put(recordSpec(), bytesOf("graph B"), bytesOf("record B"));
    for(int i = 0; i < 20; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(recordSpec(), bytesOf("graph A"))), "record A");
    EXPECT_EQ(textOf(reader->get(recordSpec(), bytesOf("graph B"))), "record B");
}

TEST(TestUnifiedCache, ReplacingOneRecordDoesNotLetTheCacheOutgrowItsCap)
{
    // Each replacement is first counted as a new entry. The prune that follows must correct
    // the estimate, not back off as if the store could not be reduced.
    Harness harness;
    harness.config.maxEntries = 10;
    NamespaceSpec rotatingRecords;
    rotatingRecords.name = "plugins/test/records";
    rotatingRecords.replaceable = true;
    auto cache = harness.makeCache();
    for(int i = 0; i < 200; ++i)
    {
        cache->put(rotatingRecords, KEY, bytesOf("version " + std::to_string(i)));
    }
    for(int i = 0; i < 40; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 10U);
}

TEST(TestUnifiedCache, LoweredCapsApplyWithoutChangingTheRoot)
{
    Harness harness;
    harness.config.maxEntries = 100;
    auto cache = harness.makeCache();
    for(int i = 0; i < 10; ++i)
    {
        cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
    }
    harness.config.maxEntries = 4;
    EXPECT_EQ(cache->info().maxEntries, 4U);
    cache->put(codeSpec(), bytesOf("one more"), bytesOf("value"));
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 4U);
}

RecordMergeRule appendRule()
{
    return [](const std::optional<ConstBytes>& existing,
              ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        std::vector<uint8_t> merged;
        if(existing)
        {
            merged.assign(existing->data, existing->data + existing->size);
        }
        merged.insert(merged.end(), incoming.data, incoming.data + incoming.size);
        return merged;
    };
}

TEST(TestUnifiedCache, AMergedValueOverTheLimitIsNotStored)
{
    for(const bool persistent : {true, false})
    {
        Harness harness;
        if(!persistent)
        {
            harness.placement.l1Root.reset();
        }
        auto spec = recordSpec();
        spec.maxEntryBytes = 4;
        auto cache = harness.makeCache();
        ASSERT_NE(cache->merge(spec, KEY, bytesOf("abcd"), appendRule()), CacheWrite::FAILED);
        // Each value fits, but the merged result does not.
        EXPECT_EQ(cache->merge(spec, KEY, bytesOf("e"), appendRule()), CacheWrite::SKIPPED)
            << (persistent ? "persistent" : "memory only");
        EXPECT_EQ(textOf(cache->get(spec, KEY)), "abcd");
        EXPECT_EQ(cache->counters(spec.name).oversize, 1U);
        if(persistent)
        {
            EXPECT_EQ(textOf(harness.makeCache()->get(spec, KEY)), "abcd");
        }
    }
}

TEST(TestUnifiedCache, ACheapResultOverTheLimitIsReturnedButNotCached)
{
    Harness harness;
    auto spec = codeSpec();
    spec.maxEntryBytes = 4;
    spec.minCostToPersist = std::chrono::seconds(10);
    auto cache = harness.makeCache();
    const auto result = cache->getOrCreate(
        spec, KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("too large")); });
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, bytesOf("too large"));
    EXPECT_FALSE(cache->get(spec, KEY).has_value());
    EXPECT_EQ(cache->counters(spec.name).oversize, 1U);
}

TEST(TestUnifiedCache, ConcurrentMergesOfOneKeyKeepTheWinnerInProcessMemory)
{
    // Longer wins. Rules for one key must not overlap in a process, or a narrower result
    // published to L0 after a wider one would be served from then on (§7.4).
    for(const bool persistent : {true, false})
    {
        Harness harness;
        if(!persistent)
        {
            harness.placement.l1Root.reset();
        }
        auto cache = harness.makeCache();
        std::atomic<int> inRule{0};
        std::atomic<int> overlaps{0};
        const RecordMergeRule longerWins
            = [&](const std::optional<ConstBytes>& existing,
                  ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
            if(++inRule > 1)
            {
                ++overlaps;
            }
            // Long enough that unserialized merges of the same key would overlap here.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            --inRule;
            if(existing && existing->size >= incoming.size)
            {
                return std::nullopt;
            }
            return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
        };

        constexpr size_t THREADS = 8;
        std::vector<std::thread> threads;
        threads.reserve(THREADS);
        for(size_t t = 0; t < THREADS; ++t)
        {
            threads.emplace_back([&cache, &longerWins, t] {
                cache->merge(recordSpec(), KEY, bytesOf(std::string(t + 1, 'x')), longerWins);
            });
        }
        for(auto& thread : threads)
        {
            thread.join();
        }
        EXPECT_EQ(overlaps.load(), 0) << (persistent ? "persistent" : "memory only");
        EXPECT_EQ(textOf(cache->get(recordSpec(), KEY)), std::string(THREADS, 'x'))
            << (persistent ? "persistent" : "memory only");
    }
}

TEST(TestUnifiedCache, AFailedProducerIsNotCached)
{
    Harness harness;
    auto cache = harness.makeCache();
    EXPECT_EQ(
        cache->getOrCreate(codeSpec(), KEY, [] { return std::optional<std::vector<uint8_t>>{}; }),
        nullptr);
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, CheapResultsStayInProcessMemory)
{
    Harness harness;
    auto spec = codeSpec();
    spec.minCostToPersist = std::chrono::seconds(10);
    auto cache = harness.makeCache();
    cache->getOrCreate(spec, KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("v")); });
    EXPECT_EQ(textOf(cache->get(spec, KEY)), "v");
    EXPECT_FALSE(harness.makeCache()->get(spec, KEY).has_value()) << "a cheap result was persisted";
}

TEST(TestUnifiedCache, VerificationModeReportsAStaleCachedValue)
{
    Harness harness;
    harness.makeCache()->put(codeSpec(), KEY, bytesOf("old bytes"));
    harness.config.verify = true;
    auto cache = harness.makeCache();
    const auto result = cache->getOrCreate(
        codeSpec(), KEY, [] { return std::optional<std::vector<uint8_t>>(bytesOf("new bytes")); });
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, bytesOf("new bytes"));
    EXPECT_EQ(cache->counters("plugins/test/code").verifyMismatches, 1U);
}

TEST(TestUnifiedCache, ClearEmptiesBothTiers)
{
    Harness harness;
    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("v"));
    EXPECT_TRUE(cache->clear());
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value());
}

TEST(TestUnifiedCache, InfoReportsPlacementAndUsage)
{
    Harness harness;
    harness.placement.warnings = {"moved the cache"};
    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("v"));
    const auto info = cache->info();
    EXPECT_EQ(info.configuredRoot, std::filesystem::path("/test/root"));
    ASSERT_TRUE(info.l1Root.has_value());
    EXPECT_EQ(info.placementSummary, "test placement");
    EXPECT_EQ(info.placementWarnings.size(), 1U);
    ASSERT_TRUE(info.usage.has_value());
    EXPECT_EQ(info.usage->rotatingEntries, 1U);
    EXPECT_EQ(info.counters.at("plugins/test/code").writes, 1U);
}

TEST(TestUnifiedCache, EmptyNegativeEntriesAreBoundedByTheL0EntryCap)
{
    // Empty values used to cost nothing against the L0 byte budget, so negative entries could
    // grow process memory without bound.
    Harness harness;
    harness.config.persistenceDisabled = true;
    auto cache = harness.makeCache();
    const auto keyFor = [](uint64_t i) { return bytesOf("negative " + std::to_string(i)); };
    const std::vector<uint8_t> empty;
    for(uint64_t i = 0; i <= CacheLimitDefaults::L0_MAX_ENTRIES; ++i)
    {
        cache->put(codeSpec(), keyFor(i), empty, CACHE_ENTRY_NEGATIVE);
    }
    // One past the cap: the least recently used entry made room.
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(0)).has_value());
    EXPECT_TRUE(cache->get(codeSpec(), keyFor(1)).has_value());
    const auto newest = cache->get(codeSpec(), keyFor(CacheLimitDefaults::L0_MAX_ENTRIES));
    ASSERT_TRUE(newest.has_value());
    ASSERT_NE(newest->bytes, nullptr);
    EXPECT_TRUE(newest->bytes->empty());
    EXPECT_NE(newest->flags & CACHE_ENTRY_NEGATIVE, 0);
}

TEST(TestUnifiedCache, L0ChargesEntriesForTheirKeys)
{
    Harness harness;
    harness.config.persistenceDisabled = true;
    harness.tuning.l0MaxBytes = 64ULL << 10U;
    auto cache = harness.makeCache();
    // Sixteen 4 KiB keys, each held twice, exceed 64 KiB although every value is empty.
    const auto keyFor = [](int i) { return bytesOf(std::to_string(i) + std::string(4096, 'k')); };
    const std::vector<uint8_t> empty;
    for(int i = 0; i < 16; ++i)
    {
        cache->put(codeSpec(), keyFor(i), empty, CACHE_ENTRY_NEGATIVE);
    }
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(0)).has_value());
    EXPECT_TRUE(cache->get(codeSpec(), keyFor(15)).has_value());
}

TEST(TestUnifiedCache, L0HitsRefreshAWrittenEntryInL1OncePerInterval)
{
    Harness harness;
    auto cache = harness.makeCache();
    ASSERT_EQ(cache->put(codeSpec(), KEY, bytesOf("code")), CacheWrite::STORED);
    const auto hit = [&] {
        for(int i = 0; i < 10; ++i)
        {
            ASSERT_EQ(textOf(cache->get(codeSpec(), KEY)), "code");
        }
    };

    // Just written, so L1 already holds it as recent.
    hit();
    EXPECT_EQ(harness.lastStore->touches.load(), 0);

    harness.now += harness.tuning.l1TouchInterval;
    hit();
    EXPECT_EQ(harness.lastStore->touches.load(), 1);

    harness.now += harness.tuning.l1TouchInterval / 2;
    hit();
    EXPECT_EQ(harness.lastStore->touches.load(), 1);

    harness.now += harness.tuning.l1TouchInterval / 2;
    hit();
    EXPECT_EQ(harness.lastStore->touches.load(), 2);
    EXPECT_EQ(cache->counters("plugins/test/code").hitsL0, 40U);
}

TEST(TestUnifiedCache, L0HitsRefreshAnEntryReadFromL1OncePerInterval)
{
    Harness harness;
    harness.makeCache()->put(codeSpec(), KEY, bytesOf("code"));
    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL1, 1U);
    // The L1 read itself is a use.
    EXPECT_EQ(harness.lastStore->touches.load(), 1);

    for(int i = 0; i < 10; ++i)
    {
        EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code");
    }
    EXPECT_EQ(harness.lastStore->touches.load(), 1);

    harness.now += harness.tuning.l1TouchInterval;
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code");
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code");
    EXPECT_EQ(harness.lastStore->touches.load(), 2);
}

TEST(TestUnifiedCache, L0HitsOnAMemoryOnlyEntryDoNotTouchL1)
{
    Harness harness;
    harness.config.namespaceModes = {{"plugins/*/code", NamespaceMode::MEMORY}};
    auto cache = harness.makeCache();
    ASSERT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::MEMORY_ONLY);
    harness.now += 2 * harness.tuning.l1TouchInterval;
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "v");
    EXPECT_EQ(harness.lastStore->touches.load(), 0);
}

TEST(TestUnifiedCache, ThePinnedByteReserveHasACeiling)
{
    struct Case
    {
        uint64_t maxBytes;
        uint64_t pinnedBytes;
    };
    // A quarter of the byte cap, but never more than 128 MiB (§8.7).
    for(const auto& c : {Case{20ULL << 30U, 128ULL << 20U}, Case{256ULL << 20U, 64ULL << 20U}})
    {
        Harness harness;
        harness.config.maxBytes = c.maxBytes;
        harness.config.maxEntries = 4;
        auto cache = harness.makeCache();
        for(int i = 0; i < 5; ++i)
        {
            cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
        }
        ASSERT_EQ(harness.lastStore->prunes.load(), 1) << c.maxBytes;
        const auto target = harness.lastStore->lastPruneTarget();
        EXPECT_EQ(target.pinnedMaxBytes, c.pinnedBytes) << c.maxBytes;
        // The entry reserve stays a quarter of the entry cap.
        EXPECT_EQ(target.pinnedMaxEntries, 1U) << c.maxBytes;
    }
}

TEST(TestUnifiedCache, UsageIsReadAgainAfterSoManyWrites)
{
    Harness harness;
    harness.tuning.usageResyncWrites = 4;
    auto cache = harness.makeCache();
    // The first write reads usage; the next four advance the estimate.
    for(int i = 0; i < 5; ++i)
    {
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value")),
                  CacheWrite::STORED);
    }
    EXPECT_EQ(harness.lastStore->usages.load(), 1);
    cache->put(codeSpec(), bytesOf("key5"), bytesOf("value"));
    EXPECT_EQ(harness.lastStore->usages.load(), 2);
}

TEST(TestUnifiedCache, UsageIsReadAgainAfterSoLong)
{
    Harness harness;
    auto cache = harness.makeCache();
    cache->put(codeSpec(), bytesOf("key0"), bytesOf("value"));
    cache->put(codeSpec(), bytesOf("key1"), bytesOf("value"));
    EXPECT_EQ(harness.lastStore->usages.load(), 1);
    harness.now += harness.tuning.usageResyncInterval;
    cache->put(codeSpec(), bytesOf("key2"), bytesOf("value"));
    EXPECT_EQ(harness.lastStore->usages.load(), 2);
}

TEST(TestUnifiedCache, ProcessesSharingARootDoNotEachOvershootTheCap)
{
    // Each "process" advances only its own estimate, so without reading usage again the first
    // would believe it holds 10 entries while the root holds 18.
    Harness harness;
    harness.config.maxEntries = 10;
    harness.tuning.usageResyncWrites = 4;
    auto first = harness.makeCache();
    auto second = harness.makeCache();
    first->put(codeSpec(), bytesOf("first0"), bytesOf("value"));
    for(int i = 0; i < 8; ++i)
    {
        second->put(codeSpec(), bytesOf("second" + std::to_string(i)), bytesOf("value"));
    }
    for(int i = 1; i < 10; ++i)
    {
        first->put(codeSpec(), bytesOf("first" + std::to_string(i)), bytesOf("value"));
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 10U);
}

TEST(TestUnifiedCache, ARelocatedRootThatIsNotPrivateIsNotWritten)
{
    Harness harness;
    harness.placement.relocated = true;
    harness.rootState = DirectoryState::NOT_PRIVATE;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code")), CacheWrite::MEMORY_ONLY);
    ASSERT_EQ(harness.preparedRelocated.size(), 1U);
    EXPECT_TRUE(harness.preparedRelocated.front()) << "prepared as a configured root";
    EXPECT_EQ(harness.lastStore->puts.load(), 0);
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "code") << "the value stays in process memory";

    Harness configured;
    EXPECT_EQ(configured.makeCache()->put(codeSpec(), KEY, bytesOf("code")), CacheWrite::STORED);
    ASSERT_EQ(configured.preparedRelocated.size(), 1U);
    EXPECT_FALSE(configured.preparedRelocated.front()) << "prepared as a relocated root";
}

TEST(TestUnifiedCache, AnUnpreparedRelocatedRootThatTurnsNonPrivateIsNotRead)
{
    Harness writer;
    ASSERT_EQ(writer.makeCache()->put(codeSpec(), KEY, bytesOf("planted")), CacheWrite::STORED);

    Harness victim;
    victim.l1 = writer.l1;
    victim.placement.relocated = true;
    victim.relocatedReadState = DirectoryState::NOT_PRIVATE;
    auto cache = victim.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(victim.lastStore->gets.load(), 0);
    // Once latched unusable, later writes stay in memory without preparing the tainted root.
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("local")), CacheWrite::MEMORY_ONLY);
    EXPECT_TRUE(victim.preparedRelocated.empty());
}

TEST(TestUnifiedCache, AnUnknownFlagOrNewerFormatEntryIsAMissAndIsKeptInPlace)
{
    Harness harness;
    ASSERT_EQ(harness.makeCache()->put(recordSpec(), KEY, bytesOf("newer build")),
              CacheWrite::STORED);
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(harness.l1->enumerate("selection", digests), StoreStatus::OK);
    ASSERT_EQ(digests.size(), 1U);
    const CacheAddress address{"selection", digests.front(), true};

    std::vector<uint8_t> framed;
    ASSERT_EQ(harness.l1->get(address, framed), StoreStatus::OK);
    constexpr size_t FLAGS_OFFSET = 6;
    framed[FLAGS_OFFSET] = static_cast<uint8_t>(framed[FLAGS_OFFSET] | (1U << 3U));
    constexpr size_t CHECKSUM_BYTES = std::tuple_size_v<Sha256Digest>;
    const auto checksum
        = hipdnn_data_sdk::utilities::sha256(framed.data(), framed.size() - CHECKSUM_BYTES);
    std::copy(checksum.begin(), checksum.end(), framed.end() - CHECKSUM_BYTES);
    ASSERT_EQ(harness.l1->put(address, framed, PutMode::REPLACE), StoreStatus::OK);

    auto older = harness.makeCache();
    EXPECT_FALSE(older->get(recordSpec(), KEY).has_value());
    EXPECT_EQ(older->counters("selection").badEntries, 0U);
    std::vector<uint8_t> afterGet;
    ASSERT_EQ(harness.l1->get(address, afterGet), StoreStatus::OK) << "deleted newer build's entry";
    EXPECT_EQ(afterGet, framed);

    const RecordMergeRule alwaysReplace
        = [](const std::optional<ConstBytes>&,
             ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };
    EXPECT_EQ(older->merge(recordSpec(), KEY, bytesOf("older model"), alwaysReplace),
              CacheWrite::KEPT_EXISTING);
    std::vector<uint8_t> afterMerge;
    ASSERT_EQ(harness.l1->get(address, afterMerge), StoreStatus::OK);
    EXPECT_EQ(afterMerge, framed) << "merge clobbered newer build's entry";
    EXPECT_EQ(textOf(older->get(recordSpec(), KEY)), "older model");
}

TEST(TestUnifiedCache, PutIfAbsentOnReplaceableNamespacePreservesReplaceableFlagAndWinner)
{
    Harness harness;
    auto first = harness.makeCache();
    auto second = harness.makeCache();
    EXPECT_EQ(first->put(recordSpec(), KEY, bytesOf("winner"), 0, PutMode::IF_ABSENT),
              CacheWrite::STORED);
    EXPECT_EQ(second->put(recordSpec(), KEY, bytesOf("loser"), 0, PutMode::IF_ABSENT),
              CacheWrite::KEPT_EXISTING);
    EXPECT_EQ(textOf(second->get(recordSpec(), KEY)), "winner");

    std::vector<Sha256Digest> digests;
    ASSERT_EQ(harness.l1->enumerate("selection", digests), StoreStatus::OK);
    std::vector<uint8_t> framed;
    ASSERT_EQ(harness.l1->get({"selection", digests.front(), true}, framed), StoreStatus::OK);
    const auto entry
        = hipdnn_data_sdk::utilities::cache::readFramedCacheEntry(framed, "selection", 1, KEY);
    ASSERT_EQ(entry.check, hipdnn_data_sdk::utilities::cache::FrameCheck::OK);
    EXPECT_NE(entry.flags & hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_REPLACEABLE, 0U);
}

TEST(TestUnifiedCache, SharedL1IsNotPrunedAtRuntime)
{
    Harness harness;
    harness.placement.l1Kind = FilesystemKind::SHARED;
    harness.config.maxEntries = 2;
    auto cache = harness.makeCache();
    for(int i = 0; i < 5; ++i)
    {
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("k" + std::to_string(i)), bytesOf("code")),
                  CacheWrite::STORED);
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingEntries, 5U);
}

TEST(TestUnifiedCache, LargeWritesTriggerUsageResyncBeforeWriteCountThreshold)
{
    Harness harness;
    harness.config.maxBytes = 800;
    harness.tuning.usageResyncWrites = 1000;
    auto first = harness.makeCache();
    auto second = harness.makeCache();
    const std::string payload(120, 'x');

    ASSERT_EQ(first->put(codeSpec(), bytesOf("f0"), bytesOf(payload)), CacheWrite::STORED);
    for(int i = 0; i < 4; ++i)
    {
        ASSERT_EQ(second->put(codeSpec(), bytesOf("s" + std::to_string(i)), bytesOf(payload)),
                  CacheWrite::STORED);
    }
    // first's own writes stay below 800 B, yet crossing maxBytes/8 resyncs against second's writes.
    for(int i = 1; i <= 3; ++i)
    {
        ASSERT_EQ(first->put(codeSpec(), bytesOf("f" + std::to_string(i)), bytesOf(payload)),
                  CacheWrite::STORED);
    }
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingBytes, 800U);
}

// L2: the shared tier (RFC 0026 §8.5, §11.2).

/// Writes @p value into @p store as the cache does, so the store can act as an L2 source.
void seed(const std::shared_ptr<ICacheStore>& store,
          const NamespaceSpec& spec,
          const std::vector<uint8_t>& key,
          const std::string& value)
{
    Harness writer;
    writer.l1 = store;
    ASSERT_EQ(writer.makeCache()->put(spec, key, bytesOf(value)), CacheWrite::STORED);
}

CacheAddress addressOf(const NamespaceSpec& spec, const std::vector<uint8_t>& key)
{
    return {spec.name,
            hipdnn_data_sdk::utilities::cache::cacheEntryDigest(spec.name, spec.schemaVersion, key),
            spec.pinned};
}

RecordMergeRule longerWinsRule()
{
    return [](const std::optional<ConstBytes>& existing,
              ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        if(existing && existing->size >= incoming.size)
        {
            return std::nullopt;
        }
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };
}

int writesTo(const SharedStore& store)
{
    return store.puts.load() + store.merges.load() + store.removes.load();
}

/// A directory removed at the end of the test.
struct ScopedDirectory
{
    std::filesystem::path path;

    ScopedDirectory()
    {
        std::random_device device;
        path = std::filesystem::temp_directory_path()
               / ("hipdnn_TestUnifiedCache_" + std::to_string(device()) + std::to_string(device()));
        std::filesystem::create_directories(path);
    }
    ~ScopedDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    ScopedDirectory(const ScopedDirectory&) = delete;
    ScopedDirectory& operator=(const ScopedDirectory&) = delete;
};

/// Every file under @p root with its size and modification time.
std::map<std::string, std::pair<uintmax_t, std::filesystem::file_time_type>>
    snapshot(const std::filesystem::path& root)
{
    std::map<std::string, std::pair<uintmax_t, std::filesystem::file_time_type>> files;
    for(const auto& entry : std::filesystem::recursive_directory_iterator(root))
    {
        files[entry.path().u8string()]
            = {entry.is_regular_file() ? entry.file_size() : 0, entry.last_write_time()};
    }
    return files;
}

TEST(TestUnifiedCache, L2SourcesAreReadInOrderAfterAnL1Miss)
{
    Harness harness;
    const auto first = harness.addSource("file:///l2/first");
    const auto second = harness.addSource("file:///l2/second");

    seed(second, codeSpec(), KEY, "from second");
    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "from second");
    EXPECT_EQ(cache->counters("plugins/test/code").hitsL2, 1U);
    EXPECT_EQ(cache->counters("plugins/test/code").misses, 0U);

    const auto inBoth = bytesOf("in both sources");
    seed(first, codeSpec(), inBoth, "from first");
    seed(second, codeSpec(), inBoth, "from second");
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), inBoth)), "from first");

    const auto inL1 = bytesOf("in L1 too");
    seed(first, codeSpec(), inL1, "from L2");
    seed(harness.l1, codeSpec(), inL1, "from L1");
    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), inL1)), "from L1");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL2, 0U);
}

TEST(TestUnifiedCache, L2LookupOrderIsEnvironmentRelocatedRootSiteShipped)
{
    Harness harness;
    harness.placement.relocatedFrom = std::filesystem::path("/shared/root");
    // Two shipped sources: one per visible device arch, in device order.
    const std::vector<std::string> order{"file:///env",
                                         "file:///shared/root",
                                         "file:///site",
                                         "file:///shipped/gfx942",
                                         "file:///shipped/gfx90a"};
    for(const auto& url : order)
    {
        harness.sources[url] = std::make_shared<MemoryCacheStore>(url);
    }
    harness.config.l2Sources = {order[0]};
    harness.config.l2SiteSources = {order[2]};
    harness.config.l2ShippedSources = {order[3], order[4]};

    // Key i is held by source i and every source after it, so source i must answer.
    for(size_t i = 0; i < order.size(); ++i)
    {
        const auto key = bytesOf("key" + std::to_string(i));
        for(size_t j = i; j < order.size(); ++j)
        {
            seed(harness.sources[order[j]], codeSpec(), key, order[j]);
        }
        EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), key)), order[i]);
    }

    const auto info = harness.makeCache()->info();
    ASSERT_EQ(info.l2Sources.size(), order.size());
    const std::vector<L2Origin> origins{L2Origin::ENVIRONMENT,
                                        L2Origin::RELOCATED_ROOT,
                                        L2Origin::SITE,
                                        L2Origin::SHIPPED,
                                        L2Origin::SHIPPED};
    for(size_t i = 0; i < order.size(); ++i)
    {
        EXPECT_EQ(info.l2Sources[i].url, order[i]);
        EXPECT_EQ(info.l2Sources[i].origin, origins[i]);
        EXPECT_TRUE(info.l2Sources[i].opened);
    }
}

TEST(TestUnifiedCache, ASourceNamedTwiceIsReadOnce)
{
    Harness harness;
    const std::string url = "file:///l2/shared";
    harness.addSource(url);
    harness.config.l2Sources.push_back(url);
    harness.config.l2SiteSources = {url};
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(harness.lastSources.at(url)->gets.load(), 1);
    EXPECT_EQ(cache->info().l2Sources.size(), 1U);
}

TEST(TestUnifiedCache, AnL2HitIsCopiedIntoL1AndL2IsNotWritten)
{
    Harness harness;
    const std::string url = "file:///l2";
    const auto source = harness.addSource(url);
    seed(source, codeSpec(), KEY, "code object");
    seed(source, recordSpec(), KEY, "record");

    auto first = harness.makeCache();
    EXPECT_EQ(textOf(first->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(textOf(first->get(recordSpec(), KEY)), "record");
    EXPECT_EQ(writesTo(*harness.lastSources.at(url)), 0) << "the lookup wrote to L2";

    // Another process on the node now finds both in L1.
    auto second = harness.makeCache();
    EXPECT_EQ(textOf(second->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(textOf(second->get(recordSpec(), KEY)), "record");
    for(const auto* name : {"plugins/test/code", "selection"})
    {
        EXPECT_EQ(second->counters(name).hitsL1, 1U) << name;
        EXPECT_EQ(second->counters(name).hitsL2, 0U) << name;
    }
}

TEST(TestUnifiedCache, AnL2CopyNeverReplacesABetterRecordInL1)
{
    Harness harness;
    auto spec = recordSpec();
    spec.mergeRule = longerWinsRule();
    seed(harness.addSource("file:///l2"), spec, KEY, "narrow");

    auto cache = harness.makeCache();
    ASSERT_FALSE(cache->get(spec, bytesOf("unrelated")).has_value());
    // Another process writes a wider record to L1 just after this lookup misses there.
    harness.lastStore->onMiss = [&harness, &spec] { seed(harness.l1, spec, KEY, "wider sweep"); };

    EXPECT_EQ(textOf(cache->get(spec, KEY)), "wider sweep");
    EXPECT_EQ(textOf(harness.makeCache()->get(spec, KEY)), "wider sweep");
}

TEST(TestUnifiedCache, AnL2CopyKeepsAWriteOnceEntryAlreadyInL1)
{
    Harness harness;
    seed(harness.addSource("file:///l2"), codeSpec(), KEY, "from L2");

    auto cache = harness.makeCache();
    ASSERT_FALSE(cache->get(codeSpec(), bytesOf("unrelated")).has_value());
    // Another process compiles the same key into L1 just after this lookup misses there.
    harness.lastStore->onMiss = [&harness] { seed(harness.l1, codeSpec(), KEY, "compiled"); };

    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "from L2");
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), KEY)), "compiled");
}

TEST(TestUnifiedCache, AnInvalidRecordFallsThroughToTheNextTier)
{
    const auto startsWithValid = [](ConstBytes value) {
        const std::string text(value.data, value.data + value.size);
        return text.rfind("valid", 0) == 0;
    };
    Harness harness;
    auto spec = recordSpec();
    spec.isValid = startsWithValid;
    // A valid record replaces an invalid one (§7.4, merge rule 1).
    spec.mergeRule = [startsWithValid](const std::optional<ConstBytes>& existing,
                                       ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        if(existing && startsWithValid(*existing))
        {
            return std::nullopt;
        }
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };
    seed(harness.l1, spec, KEY, "invalid in L1");
    seed(harness.addSource("file:///l2/first"), spec, KEY, "invalid in first");
    seed(harness.addSource("file:///l2/second"), spec, KEY, "valid in second");

    EXPECT_EQ(textOf(harness.makeCache()->get(spec, KEY)), "valid in second");

    // The copy replaced the invalid record in L1.
    harness.config.l2Sources.clear();
    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(spec, KEY)), "valid in second");
    EXPECT_EQ(reader->counters("selection").hitsL1, 1U);
}

TEST(TestUnifiedCache, ADamagedOrForeignL2EntryIsAMissAndStaysInPlace)
{
    Harness harness;
    const std::string damagedUrl = "file:///l2/damaged";
    const std::string foreignUrl = "file:///l2/foreign";
    const auto damaged = harness.addSource(damagedUrl);
    const auto foreign = harness.addSource(foreignUrl);
    seed(harness.addSource("file:///l2/good"), codeSpec(), KEY, "good copy");
    const auto code = codeSpec();
    const auto address = addressOf(code, KEY);

    // Flip one byte of the entry in the first source.
    seed(damaged, codeSpec(), KEY, "code object");
    std::vector<uint8_t> damagedBytes;
    ASSERT_EQ(damaged->get(address, damagedBytes), StoreStatus::OK);
    damagedBytes[damagedBytes.size() / 2] ^= 0x40U;
    ASSERT_EQ(damaged->put(address, damagedBytes, PutMode::REPLACE), StoreStatus::OK);

    // Plant another key's entry at this key's address in the second, as a collision would.
    const auto otherKey = bytesOf("other key");
    seed(foreign, codeSpec(), otherKey, "other value");
    std::vector<uint8_t> foreignBytes;
    ASSERT_EQ(foreign->get(addressOf(codeSpec(), otherKey), foreignBytes), StoreStatus::OK);
    ASSERT_EQ(foreign->put(address, foreignBytes, PutMode::REPLACE), StoreStatus::OK);

    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "good copy");
    EXPECT_EQ(cache->counters("plugins/test/code").badEntries, 2U);
    EXPECT_EQ(writesTo(*harness.lastSources.at(damagedUrl)), 0);
    EXPECT_EQ(writesTo(*harness.lastSources.at(foreignUrl)), 0);
    std::vector<uint8_t> after;
    ASSERT_EQ(damaged->get(address, after), StoreStatus::OK) << "the damaged entry was removed";
    EXPECT_EQ(after, damagedBytes);
    ASSERT_EQ(foreign->get(address, after), StoreStatus::OK) << "the foreign entry was removed";
    EXPECT_EQ(after, foreignBytes);
}

TEST(TestUnifiedCache, AnL2EntryOverTheNamespaceLimitIsAMiss)
{
    Harness harness;
    seed(harness.addSource("file:///l2"), codeSpec(), KEY, "too large for the reader");
    auto spec = codeSpec();
    spec.maxEntryBytes = 4;
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(spec, KEY).has_value());
    EXPECT_EQ(cache->counters(spec.name).oversize, 1U);
}

TEST(TestUnifiedCache, AFailingL2SourceNeitherBlocksL1NorLaterSourcesAndIsBackedOff)
{
    Harness harness;
    const std::string down = "postgresql://down.example/cache";
    harness.addSource(down);
    harness.sourceFaults[down].timeoutGets = true;
    seed(harness.addSource("file:///l2/up"), codeSpec(), KEY, "from the next source");
    // As openSharedSource() wraps every networked source (C9).
    harness.wrapSource = [](std::unique_ptr<ICacheStore> store) -> std::unique_ptr<ICacheStore> {
        BackoffOptions options;
        options.firstBackoff = std::chrono::minutes(1);
        return std::make_unique<BackoffCacheStore>(std::move(store), std::move(options));
    };

    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "from the next source");
    for(int i = 0; i < 10; ++i)
    {
        EXPECT_FALSE(cache->get(codeSpec(), bytesOf("missing " + std::to_string(i))).has_value());
    }
    // Three timeouts in a row start the back-off; later lookups skip the source.
    EXPECT_EQ(harness.lastSources.at(down)->gets.load(), 3);

    EXPECT_EQ(cache->put(codeSpec(), bytesOf("local"), bytesOf("value")), CacheWrite::STORED);
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), bytesOf("local"))), "value");
}

TEST(TestUnifiedCache, OnlyNamespacesInModeFullReadL2)
{
    Harness harness;
    const std::string url = "file:///l2";
    seed(harness.addSource(url), codeSpec(), KEY, "shared");

    harness.config.namespaceModes = {{"plugins/test/code", NamespaceMode::LOCAL}};
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(harness.lastSources.count(url), 0U) << "a local namespace opened an L2 source";

    harness.config.namespaceModes = {};
    harness.config.persistenceDisabled = true;
    EXPECT_FALSE(harness.makeCache()->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(harness.lastSources.count(url), 0U) << "HIPDNN_DISABLE_CACHE still read L2";

    harness.config.persistenceDisabled = false;
    harness.config.namespaceModes = {{"plugins/test/code", NamespaceMode::FULL}};
    EXPECT_EQ(textOf(harness.makeCache()->get(codeSpec(), KEY)), "shared");
}

TEST(TestUnifiedCache, ALocalOnlyNamespaceNeverReadsL2)
{
    Harness harness;
    const std::string url = "file:///l2";
    const auto source = harness.addSource(url);
    seed(source, localOnlySpec(), KEY, "another node's");
    seed(source, codeSpec(), KEY, "shared");

    // Even configured FULL, it stops at L1.
    harness.config.namespaceModes = {{"plugins/test/local", NamespaceMode::FULL}};
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(localOnlySpec(), KEY).has_value());
    EXPECT_EQ(cache->counters("plugins/test/local").hitsL2, 0U);
    EXPECT_EQ(cache->counters("plugins/test/local").misses, 1U);
    EXPECT_EQ(harness.lastSources.count(url), 0U) << "a local-only namespace opened an L2 source";

    // An ordinary namespace in the same process still reads it.
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "shared");
    ASSERT_EQ(harness.lastSources.count(url), 1U);
    EXPECT_EQ(harness.lastSources[url]->gets, 1);
}

TEST(TestUnifiedCache, TurningL2DefaultsOffDropsTheSiteAndShippedSources)
{
    Harness harness;
    const std::string site = "file:///site";
    const std::string shipped = "file:///shipped";
    harness.sources[site] = std::make_shared<MemoryCacheStore>(site);
    harness.sources[shipped] = std::make_shared<MemoryCacheStore>(shipped);
    harness.config.l2SiteSources = {site};
    harness.config.l2ShippedSources = {shipped};
    const auto shippedKey = bytesOf("shipped key");
    seed(harness.sources[site], codeSpec(), KEY, "site");
    seed(harness.sources[shipped], codeSpec(), shippedKey, "shipped");

    harness.config.l2Defaults = false;
    auto off = harness.makeCache();
    EXPECT_FALSE(off->get(codeSpec(), KEY).has_value());
    EXPECT_FALSE(off->get(codeSpec(), shippedKey).has_value());
    EXPECT_TRUE(off->info().l2Sources.empty());

    harness.config.l2Defaults = true;
    auto on = harness.makeCache();
    EXPECT_EQ(textOf(on->get(codeSpec(), KEY)), "site");
    EXPECT_EQ(textOf(on->get(codeSpec(), shippedKey)), "shipped");
}

TEST(TestUnifiedCache, UnderSecureExecutionCodeIsNotReadFromTheRelocatedRoot)
{
    // HIPDNN_CACHE_L2 is read with getSecureEnv, so under secure execution the core sees no
    // environment sources. The relocated root comes from HOME, so code skips it too (§9.3).
    Harness harness;
    harness.placement.relocatedFrom = std::filesystem::path("/shared/root");
    harness.placement.codeAllowed = false;
    const std::string relocated = "file:///shared/root";
    const std::string site = "file:///site";
    harness.sources[relocated] = std::make_shared<MemoryCacheStore>(relocated);
    harness.sources[site] = std::make_shared<MemoryCacheStore>(site);
    harness.config.l2SiteSources = {site};
    const auto siteKey = bytesOf("site key");
    seed(harness.sources[relocated], codeSpec(), KEY, "user code");
    seed(harness.sources[relocated], recordSpec(), KEY, "user record");
    seed(harness.sources[site], codeSpec(), siteKey, "site code");

    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(textOf(cache->get(recordSpec(), KEY)), "user record");
    EXPECT_EQ(textOf(cache->get(codeSpec(), siteKey)), "site code");
}

TEST(TestUnifiedCache, AnL2StoreThatIsNotSharedReadSafeIsRejected)
{
    Harness harness;
    const std::string url = "file:///l2";
    seed(harness.addSource(url), codeSpec(), KEY, "shared");
    harness.sourceFaults[url].notSharedReadSafe = true;

    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    const auto info = cache->info();
    ASSERT_EQ(info.l2Sources.size(), 1U);
    EXPECT_FALSE(info.l2Sources[0].opened);
    EXPECT_NE(info.l2Sources[0].refusal.find("not safe to read"), std::string::npos);
}

TEST(TestUnifiedCache, InfoListsL2SourcesWithPasswordsRedacted)
{
    Harness harness;
    // No store handles this URL in the harness, as in a build without PostgreSQL.
    harness.config.l2Sources = {"postgresql://user:secret@db.example/cache"};
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    const auto info = cache->info();
    ASSERT_EQ(info.l2Sources.size(), 1U);
    EXPECT_EQ(info.l2Sources[0].url.find("secret"), std::string::npos);
    EXPECT_NE(info.l2Sources[0].url.find("db.example"), std::string::npos);
    EXPECT_FALSE(info.l2Sources[0].opened);
    EXPECT_FALSE(info.l2Sources[0].refusal.empty());
}

TEST(TestUnifiedCache, WithoutL1AnL2HitStaysInProcessMemory)
{
    Harness harness;
    harness.placement.l1Root.reset();
    const std::string url = "file:///l2";
    seed(harness.addSource(url), codeSpec(), KEY, "shared");
    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "shared");
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "shared");
    EXPECT_EQ(cache->counters("plugins/test/code").hitsL2, 1U);
    EXPECT_EQ(cache->counters("plugins/test/code").hitsL0, 1U);
    EXPECT_EQ(writesTo(*harness.lastSources.at(url)), 0);
}

TEST(TestUnifiedCache, AFileL2SourceIsReadWithoutCreatingOrChangingAnything)
{
    const ScopedDirectory directory;
    const auto published = directory.path / "published";
    const auto notYet = directory.path / "not yet published";
    std::filesystem::create_directories(published);
    {
        FileStoreOptions options;
        options.root = published;
        seed(std::make_shared<FileCacheStore>(options), codeSpec(), KEY, "code object");
    }
    const auto before = snapshot(directory.path);

    Harness harness;
    harness.realSources = openSharedSource;
    // A file:// URL for the missing root, a bare path for the published one.
    harness.config.l2Sources
        = {"file://" + notYet.u8string(), normalizeL2Source(published.u8string())};
    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), KEY)), "code object");
    EXPECT_FALSE(cache->get(codeSpec(), bytesOf("missing")).has_value());

    EXPECT_FALSE(std::filesystem::exists(notYet)) << "reading a missing source created it (C3)";
    EXPECT_EQ(snapshot(directory.path), before) << "reading L2 changed it";
    auto next = harness.makeCache();
    EXPECT_EQ(textOf(next->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(next->counters("plugins/test/code").hitsL1, 1U);
}

TEST(TestUnifiedCache, AnUnsupportedOrUnreachableL2SourceIsAMiss)
{
    Harness harness;
    harness.realSources = openSharedSource;
    // Port 1 refuses connections; a build without PostgreSQL has no store for the URL.
    harness.config.l2Sources
        = {"memcached://cache.example/", "postgresql://hipdnn@127.0.0.1:1/none?connect_timeout=1"};
    auto cache = harness.makeCache();
    EXPECT_FALSE(cache->get(codeSpec(), KEY).has_value());
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::STORED);
    const auto info = cache->info();
    ASSERT_EQ(info.l2Sources.size(), 2U);
    EXPECT_FALSE(info.l2Sources[0].opened);
    EXPECT_EQ(
        info.l2Sources[1].opened,
        CacheStorePluginManager::defaultInstance().hasSchemeForUrl("postgresql://127.0.0.1/"));
}

TEST(TestUnifiedCache, APostgresL2SourceFeedsAFileL1)
{
    const auto url = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_POSTGRES_URL");
    if(url.empty())
    {
        GTEST_SKIP() << "HIPDNN_TEST_POSTGRES_URL is not set";
    }
    if(!CacheStorePluginManager::defaultInstance().hasSchemeForUrl(url))
    {
        GTEST_SKIP() << "libhipdnn_cache_postgres plugin is not built";
    }
    std::random_device device;
    const auto key = bytesOf("postgres l2 " + std::to_string(device()) + std::to_string(device()));
    const char sep = url.find('?') == std::string::npos ? '?' : '&';
    const std::shared_ptr<ICacheStore> database = CacheStorePluginManager::defaultInstance().open(
        url + sep + "hipdnn_timeout_ms=5000", true);
    ASSERT_NE(database, nullptr);
    seed(database, codeSpec(), key, "from the database");

    // The pairing users want: node-local files in front of a shared database (§8.5).
    const ScopedDirectory directory;
    Harness harness;
    FileStoreOptions fileOptions;
    fileOptions.root = directory.path;
    harness.l1 = std::make_shared<FileCacheStore>(fileOptions);
    harness.realSources = openSharedSource;
    harness.config.l2Sources = {url};

    auto cache = harness.makeCache();
    EXPECT_EQ(textOf(cache->get(codeSpec(), key)), "from the database");
    EXPECT_EQ(cache->counters("plugins/test/code").hitsL2, 1U);
    auto next = harness.makeCache();
    EXPECT_EQ(textOf(next->get(codeSpec(), key)), "from the database");
    EXPECT_EQ(next->counters("plugins/test/code").hitsL1, 1U);

    database->remove(addressOf(codeSpec(), key));
}

// Runtime writer (RFC 0026 §8.6).

/// The value @p store holds for @p key, verified as the core reads it, or "<miss>".
std::string storedText(const std::shared_ptr<ICacheStore>& store,
                       const NamespaceSpec& spec,
                       const std::vector<uint8_t>& key)
{
    std::vector<uint8_t> framed;
    if(store->get(addressOf(spec, key), framed) != StoreStatus::OK)
    {
        return "<miss>";
    }
    const auto entry = hipdnn_data_sdk::utilities::cache::readFramedCacheEntry(
        framed, spec.name, spec.schemaVersion, key);
    if(entry.check != hipdnn_data_sdk::utilities::cache::FrameCheck::OK)
    {
        return "<bad entry>";
    }
    return {entry.value.data, entry.value.data + entry.value.size};
}

TEST(TestUnifiedCache, NoProcessWritesL2UnlessNamedTheWriter)
{
    Harness harness;
    const std::string url = "file:///l2";
    const auto source = harness.addSource(url);
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(storedText(source, codeSpec(), KEY), "<miss>");
    EXPECT_EQ(harness.lastWriters.count(url), 0U);
    const auto info = cache->info();
    EXPECT_EQ(info.l2Writer, L2WriterMode::OFF);
    EXPECT_TRUE(info.l2WriterTarget.empty());
}

TEST(TestUnifiedCache, TheWriterWritesNewEntriesToTheFirstWritableSource)
{
    Harness harness;
    const std::string readOnlyUrl = "file:///l2/read-only";
    const std::string writableUrl = "file:///l2/writable";
    const auto readOnly = harness.addSource(readOnlyUrl);
    harness.sourceFaults[readOnlyUrl].readOnly = true;
    const auto target = harness.addSource(writableUrl);
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

    auto writer = harness.makeCache();
    EXPECT_EQ(writer->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(writer->counters("plugins/test/code").writesL2, 1U);
    EXPECT_EQ(writer->info().l2WriterTarget, writableUrl);
    EXPECT_EQ(storedText(readOnly, codeSpec(), KEY), "<miss>");

    // A process on another node, with its own L1, finds it in L2.
    Harness otherNode;
    otherNode.sources[writableUrl] = target;
    otherNode.config.l2Sources = {writableUrl};
    auto reader = otherNode.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL2, 1U);
}

TEST(TestUnifiedCache, WithoutAWritableEnvironmentSourceTheWriterUsesTheRelocatedRoot)
{
    Harness harness;
    harness.placement.relocatedFrom = std::filesystem::path("/shared/root");
    const std::string relocated = "file:///shared/root";
    harness.sources[relocated] = std::make_shared<MemoryCacheStore>(relocated);
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

    auto cache = harness.makeCache();
    EXPECT_EQ(cache->info().l2WriterTarget, relocated);
    EXPECT_TRUE(harness.preparedRoots.empty()) << "the info call created the writer's root";

    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(storedText(harness.sources[relocated], codeSpec(), KEY), "code object");
    EXPECT_EQ(
        harness.preparedRoots,
        (std::vector<std::string>{"/test/root", std::filesystem::path("/shared/root").u8string()}));
}

TEST(TestUnifiedCache, TheWriterSkipsASourceWhoseRootCannotBeUsed)
{
    Harness harness;
    const auto blocked = std::filesystem::path("/l2/blocked");
    harness.addSource("file://" + blocked.u8string());
    const auto next = harness.addSource("file:///l2/next");
    harness.rootStates[blocked.u8string()] = DirectoryState::NOT_A_DIRECTORY;
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("code object"));
    EXPECT_EQ(storedText(next, codeSpec(), KEY), "code object");
    EXPECT_EQ(cache->info().l2WriterTarget, "file:///l2/next");
}

TEST(TestUnifiedCache, TheWriterNeverWritesSiteOrShippedSources)
{
    Harness harness;
    const std::string site = "file:///site";
    const std::string shipped = "file:///shipped";
    harness.sources[site] = std::make_shared<MemoryCacheStore>(site);
    harness.sources[shipped] = std::make_shared<MemoryCacheStore>(shipped);
    harness.config.l2SiteSources = {site};
    harness.config.l2ShippedSources = {shipped};
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(cache->counters("plugins/test/code").writesL2, 0U);
    EXPECT_EQ(storedText(harness.sources[site], codeSpec(), KEY), "<miss>");
    EXPECT_EQ(storedText(harness.sources[shipped], codeSpec(), KEY), "<miss>");
    EXPECT_TRUE(harness.lastWriters.empty());
    const auto info = cache->info();
    EXPECT_TRUE(info.l2WriterTarget.empty());
    EXPECT_FALSE(info.l2WriterRefusal.empty());
}

TEST(TestUnifiedCache, WriterModeAllNeedsASharedWriteSafeAtomicTarget)
{
    struct Case
    {
        bool sharedWriteSafe;
        bool atomicMerge;
    };
    for(const auto& c : {Case{false, true}, Case{true, false}, Case{true, true}})
    {
        Harness harness;
        const std::string url = "file:///l2";
        const auto source = harness.addSource(url);
        harness.sourceFaults[url].sharedWriteSafe = c.sharedWriteSafe;
        harness.sourceFaults[url].noAtomicMerge = !c.atomicMerge;
        harness.config.l2Writer = L2WriterMode::ALL;
        const bool allowed = c.sharedWriteSafe && c.atomicMerge;

        auto cache = harness.makeCache();
        EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
        EXPECT_EQ(storedText(source, codeSpec(), KEY), allowed ? "code object" : "<miss>")
            << c.sharedWriteSafe << c.atomicMerge;
        EXPECT_EQ(cache->info().l2WriterRefusal.empty(), allowed);

        // One named writer may write any writable target (§8.6).
        harness.config.l2Writer = L2WriterMode::THIS_PROCESS;
        EXPECT_EQ(harness.makeCache()->put(codeSpec(), bytesOf("k2"), bytesOf("v")),
                  CacheWrite::STORED);
        EXPECT_EQ(storedText(source, codeSpec(), bytesOf("k2")), "v");
    }
}

TEST(TestUnifiedCache, TheWriterMergesRecordsThroughTheRule)
{
    for(const bool atomic : {true, false})
    {
        Harness harness;
        auto spec = recordSpec();
        spec.mergeRule = longerWinsRule();
        const std::string url = "file:///l2";
        const auto source = harness.addSource(url);
        harness.sourceFaults[url].noAtomicMerge = !atomic;
        seed(source, spec, KEY, "wider sweep");
        harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

        auto cache = harness.makeCache();
        // L1 has nothing, so L1 takes the narrow record; L2 keeps its wider one.
        EXPECT_EQ(cache->merge(spec, KEY, bytesOf("narrow"), longerWinsRule()), CacheWrite::STORED);
        EXPECT_EQ(storedText(source, spec, KEY), "wider sweep") << atomic;
        // put() of a record also goes through the namespace's rule.
        cache->put(spec, KEY, bytesOf("short"));
        EXPECT_EQ(storedText(source, spec, KEY), "wider sweep") << atomic;

        EXPECT_EQ(cache->merge(spec, KEY, bytesOf("the widest sweep"), longerWinsRule()),
                  CacheWrite::STORED);
        EXPECT_EQ(storedText(source, spec, KEY), "the widest sweep") << atomic;
        EXPECT_EQ(cache->counters("selection").writesL2, 1U) << atomic;
    }
}

TEST(TestUnifiedCache, TheWriterKeepsCodeOutOfTheRelocatedRootUnderSecureExecution)
{
    Harness harness;
    harness.placement.relocatedFrom = std::filesystem::path("/shared/root");
    harness.placement.codeAllowed = false;
    const std::string relocated = "file:///shared/root";
    harness.sources[relocated] = std::make_shared<MemoryCacheStore>(relocated);
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;

    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("code object"));
    cache->put(recordSpec(), KEY, bytesOf("record"));
    EXPECT_EQ(storedText(harness.sources[relocated], codeSpec(), KEY), "<miss>");
    EXPECT_EQ(storedText(harness.sources[relocated], recordSpec(), KEY), "record");
}

TEST(TestUnifiedCache, OnlyNamespacesInModeFullAreWrittenToL2)
{
    Harness harness;
    const auto source = harness.addSource("file:///l2");
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;
    harness.config.namespaceModes = {{"plugins/test/code", NamespaceMode::LOCAL}};
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(cache->put(recordSpec(), KEY, bytesOf("record")), CacheWrite::STORED);
    EXPECT_EQ(storedText(source, codeSpec(), KEY), "<miss>");
    EXPECT_EQ(storedText(source, recordSpec(), KEY), "record");
}

TEST(TestUnifiedCache, TheWriterNeverWritesALocalOnlyNamespaceToL2)
{
    Harness harness;
    const auto source = harness.addSource("file:///l2");
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(localOnlySpec(), KEY, bytesOf("this node's")), CacheWrite::STORED);
    EXPECT_EQ(cache->put(fileDigestSpec(), KEY, bytesOf("a digest")), CacheWrite::STORED);
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);

    EXPECT_EQ(storedText(harness.l1, localOnlySpec(), KEY), "this node's");
    EXPECT_EQ(storedText(harness.l1, fileDigestSpec(), KEY), "a digest");
    EXPECT_EQ(storedText(source, localOnlySpec(), KEY), "<miss>");
    EXPECT_EQ(storedText(source, fileDigestSpec(), KEY), "<miss>");
    EXPECT_EQ(cache->counters("plugins/test/local").writesL2, 0U);
    EXPECT_EQ(cache->counters("identity/files").writesL2, 0U);
    EXPECT_EQ(storedText(source, codeSpec(), KEY), "code object");
    EXPECT_EQ(cache->counters("plugins/test/code").writesL2, 1U);
}

TEST(TestUnifiedCache, AFailingWriterTargetLeavesL1AndTheCallerUnaffected)
{
    Harness harness;
    const std::string url = "file:///l2";
    harness.addSource(url);
    harness.sourceFaults[url].failEverything = true;
    harness.config.l2Writer = L2WriterMode::THIS_PROCESS;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(cache->merge(recordSpec(), KEY, bytesOf("record"), longerWinsRule()),
              CacheWrite::STORED);
    EXPECT_EQ(cache->counters("plugins/test/code").writeFailuresL2, 1U);
    EXPECT_EQ(cache->counters("selection").writeFailuresL2, 1U);
    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(textOf(reader->get(recordSpec(), KEY)), "record");
}

TEST(TestUnifiedCache, TheWriterPublishesToAFileSourceThatOtherNodesRead)
{
    const ScopedDirectory directory;
    const auto url = normalizeL2Source(directory.path.u8string());
    Harness writerNode;
    writerNode.realSources = openSharedSource;
    writerNode.config.l2Sources = {url};
    writerNode.config.l2Writer = L2WriterMode::THIS_PROCESS;
    auto writer = writerNode.makeCache();
    EXPECT_EQ(writer->put(codeSpec(), KEY, bytesOf("code object")), CacheWrite::STORED);
    EXPECT_EQ(writer->counters("plugins/test/code").writesL2, 1U);

    Harness readerNode;
    readerNode.realSources = openSharedSource;
    readerNode.config.l2Sources = {url};
    auto reader = readerNode.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL2, 1U);
}

TEST(TestUnifiedCache, EveryProcessMayWriteAPostgresL2)
{
    const auto url = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_POSTGRES_URL");
    if(url.empty())
    {
        GTEST_SKIP() << "HIPDNN_TEST_POSTGRES_URL is not set";
    }
    if(!CacheStorePluginManager::defaultInstance().hasSchemeForUrl(url))
    {
        GTEST_SKIP() << "libhipdnn_cache_postgres plugin is not built";
    }
    std::random_device device;
    const auto key
        = bytesOf("postgres writer " + std::to_string(device()) + std::to_string(device()));

    // The networked store is shared_write_safe and atomic_merge, so "all" is allowed (§8.6).
    Harness rank;
    rank.realSources = openSharedSource;
    rank.config.l2Sources = {url};
    rank.config.l2Writer = L2WriterMode::ALL;
    auto writer = rank.makeCache();
    EXPECT_EQ(writer->put(codeSpec(), key, bytesOf("from a rank")), CacheWrite::STORED);
    EXPECT_EQ(writer->counters("plugins/test/code").writesL2, 1U);
    EXPECT_TRUE(writer->info().l2WriterRefusal.empty());

    Harness otherNode;
    otherNode.realSources = openSharedSource;
    otherNode.config.l2Sources = {url};
    EXPECT_EQ(textOf(otherNode.makeCache()->get(codeSpec(), key)), "from a rank");

    if(auto cleanup = CacheStorePluginManager::defaultInstance().open(url, true))
    {
        const auto spec = codeSpec();
        cleanup->remove(addressOf(spec, key));
    }
}

// Maintenance calls: publish, merge, pre-warm, export, import, prune (RFC 0026 §8.6, §11.2).

/// Adds an empty store at @p url that maintenance calls can name; not an L2 source.
std::shared_ptr<ICacheStore> addStore(Harness& harness, const std::string& url)
{
    auto store = std::make_shared<MemoryCacheStore>(url);
    harness.sources[url] = store;
    return store;
}

size_t entryCount(const std::shared_ptr<ICacheStore>& store, const std::string& nameSpace)
{
    std::vector<Sha256Digest> digests;
    EXPECT_EQ(store->enumerate(nameSpace, digests), StoreStatus::OK);
    return digests.size();
}

const std::vector<std::string> BOTH_NAMESPACES{"plugins/test/code", "selection"};

TEST(TestUnifiedCache, PublishCopiesL1AndPublishingTwiceChangesNothing)
{
    Harness harness;
    const auto destination = addStore(harness, "test://shared");
    seed(harness.l1, codeSpec(), KEY, "code object");
    seed(harness.l1, recordSpec(), KEY, "record");
    auto cache = harness.makeCache();

    MaintenanceReport report;
    ASSERT_EQ(cache->publish("", "test://shared", BOTH_NAMESPACES, false, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 2U);
    EXPECT_EQ(storedText(destination, codeSpec(), KEY), "code object");
    EXPECT_EQ(storedText(destination, recordSpec(), KEY), "record");

    ASSERT_EQ(cache->publish("", "test://shared", BOTH_NAMESPACES, false, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 0U);
    EXPECT_EQ(report.skipped, 2U);
}

TEST(TestUnifiedCache, PublishKeepsAWriteOnceEntryAndReplacesADamagedOne)
{
    Harness harness;
    const auto destination = addStore(harness, "test://shared");
    seed(destination, codeSpec(), KEY, "theirs");
    seed(harness.l1, codeSpec(), KEY, "ours");
    const auto damagedKey = bytesOf("damaged in the destination");
    seed(harness.l1, codeSpec(), damagedKey, "good copy");
    const auto code = codeSpec();
    ASSERT_EQ(destination->put(addressOf(code, damagedKey), bytesOf("garbage"), PutMode::REPLACE),
              StoreStatus::OK);

    MaintenanceReport report;
    auto cache = harness.makeCache();
    ASSERT_EQ(cache->publish("", "test://shared", {"plugins/test/code"}, false, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.conflicts, 1U);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(storedText(destination, codeSpec(), KEY), "theirs");
    EXPECT_EQ(storedText(destination, codeSpec(), damagedKey), "good copy");
}

TEST(TestUnifiedCache, PublishMergesRecordsThroughTheRegisteredRule)
{
    for(const bool registered : {true, false})
    {
        Harness harness;
        const auto destination = addStore(harness, "test://shared");
        auto spec = recordSpec();
        spec.mergeRule = longerWinsRule();
        seed(destination, spec, KEY, "wider sweep");
        seed(harness.l1, spec, KEY, "narrow");
        auto cache = harness.makeCache();
        if(registered)
        {
            cache->registerNamespace(spec);
        }

        MaintenanceReport report;
        ASSERT_EQ(cache->publish("", "test://shared", {"selection"}, false, report).status,
                  MaintenanceStatus::OK);
        // Without a rule, last writer wins (§8.6).
        EXPECT_EQ(storedText(destination, spec, KEY), registered ? "wider sweep" : "narrow");
        EXPECT_EQ(report.added, registered ? 0U : 1U);
    }
}

TEST(TestUnifiedCache, PublishSkipsDamagedAndMisfiledSourceEntries)
{
    Harness harness;
    const auto destination = addStore(harness, "test://shared");
    const auto code = codeSpec();
    seed(harness.l1, codeSpec(), KEY, "code object");
    std::vector<uint8_t> framed;
    ASSERT_EQ(harness.l1->get(addressOf(code, KEY), framed), StoreStatus::OK);
    framed[framed.size() / 2] ^= 0x40U;
    ASSERT_EQ(harness.l1->put(addressOf(code, KEY), framed, PutMode::REPLACE), StoreStatus::OK);

    // A whole entry filed under another key's address, as a digest collision would leave it.
    const auto otherKey = bytesOf("other key");
    seed(harness.l1, codeSpec(), otherKey, "other value");
    std::vector<uint8_t> other;
    ASSERT_EQ(harness.l1->get(addressOf(code, otherKey), other), StoreStatus::OK);
    const auto misfiledKey = bytesOf("misfiled key");
    ASSERT_EQ(harness.l1->put(addressOf(code, misfiledKey), other, PutMode::REPLACE),
              StoreStatus::OK);

    MaintenanceReport report;
    ASSERT_EQ(harness.makeCache()
                  ->publish("", "test://shared", {"plugins/test/code"}, false, report)
                  .status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.failed, 2U);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(entryCount(destination, "plugins/test/code"), 1U);
    EXPECT_EQ(storedText(destination, codeSpec(), otherKey), "other value");
}

TEST(TestUnifiedCache, PublishCanTakeOnlyTheEntriesThisProcessUsed)
{
    Harness harness;
    const auto destination = addStore(harness, "test://shared");
    const auto unused = bytesOf("another job's key");
    seed(harness.l1, codeSpec(), KEY, "used");
    seed(harness.l1, codeSpec(), unused, "unused");
    auto cache = harness.makeCache();

    MaintenanceReport report;
    // Nothing used or registered yet: there is nothing to name.
    EXPECT_EQ(cache->publish("", "test://shared", {}, true, report).status,
              MaintenanceStatus::BAD_ARGUMENT);

    ASSERT_EQ(textOf(cache->get(codeSpec(), KEY)), "used");
    ASSERT_EQ(cache->publish("", "test://shared", {}, true, report).status, MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(storedText(destination, codeSpec(), KEY), "used");
    EXPECT_EQ(storedText(destination, codeSpec(), unused), "<miss>");
}

TEST(TestUnifiedCache, PublishDefaultsToTheRelocatedRoot)
{
    Harness harness;
    seed(harness.l1, codeSpec(), KEY, "code object");
    MaintenanceReport report;
    EXPECT_EQ(harness.makeCache()->publish("", "", {"plugins/test/code"}, false, report).status,
              MaintenanceStatus::BAD_ARGUMENT)
        << "a node-local root has no default publish target";

    harness.placement.relocatedFrom = std::filesystem::path("/shared/root");
    const auto relocated = addStore(harness, "file:///shared/root");
    ASSERT_EQ(harness.makeCache()->publish("", "", {"plugins/test/code"}, false, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(storedText(relocated, codeSpec(), KEY), "code object");
}

TEST(TestUnifiedCache, MaintenanceRefusesStoresThatCannotDoTheJob)
{
    Harness harness;
    addStore(harness, "test://shared");
    addStore(harness, "test://unlisted");
    harness.sourceFaults["test://unlisted"].notEnumerable = true;
    addStore(harness, "test://read-only");
    harness.sourceFaults["test://read-only"].readOnly = true;
    auto cache = harness.makeCache();
    const std::vector<std::string> names{"plugins/test/code"};
    MaintenanceReport report;

    EXPECT_EQ(cache->publish("test://shared", "test://shared", names, false, report).status,
              MaintenanceStatus::BAD_ARGUMENT);
    EXPECT_EQ(cache->publish("", "memcached://x/", names, false, report).status,
              MaintenanceStatus::BAD_ARGUMENT);
    EXPECT_EQ(cache->publish("test://unlisted", "test://shared", names, false, report).status,
              MaintenanceStatus::UNAVAILABLE);
    EXPECT_EQ(cache->publish("", "test://read-only", names, false, report).status,
              MaintenanceStatus::UNAVAILABLE);
    EXPECT_EQ(cache->prune("test://read-only", 1, 1, report).status,
              MaintenanceStatus::UNAVAILABLE);
    EXPECT_EQ(cache->mergeSources({}, "test://shared", names, report).status,
              MaintenanceStatus::BAD_ARGUMENT);

    harness.config.persistenceDisabled = true;
    EXPECT_EQ(harness.makeCache()->publish("", "test://shared", names, false, report).status,
              MaintenanceStatus::UNAVAILABLE);
}

TEST(TestUnifiedCache, MergingStagingSourcesInEitherOrderGivesTheSameDestination)
{
    auto spec = recordSpec();
    spec.mergeRule = longerWinsRule();
    const auto otherKey = bytesOf("other graph");
    std::vector<std::shared_ptr<ICacheStore>> results;
    for(const bool reversed : {false, true})
    {
        Harness harness;
        const auto nodeA = addStore(harness, "test://node-a");
        const auto nodeB = addStore(harness, "test://node-b");
        const auto shared = addStore(harness, "test://shared");
        seed(nodeA, spec, KEY, "a wide sweep");
        seed(nodeB, spec, KEY, "narrow");
        seed(nodeA, codeSpec(), KEY, "code from a");
        seed(nodeB, codeSpec(), otherKey, "code from b");
        auto cache = harness.makeCache();
        cache->registerNamespace(spec);

        std::vector<std::string> sources{"test://node-a", "test://node-b"};
        if(reversed)
        {
            std::swap(sources[0], sources[1]);
        }
        MaintenanceReport report;
        ASSERT_EQ(cache->mergeSources(sources, "test://shared", BOTH_NAMESPACES, report).status,
                  MaintenanceStatus::OK);
        EXPECT_EQ(report.failed, 0U);
        results.push_back(shared);
    }
    for(const auto& shared : results)
    {
        EXPECT_EQ(storedText(shared, spec, KEY), "a wide sweep");
        EXPECT_EQ(storedText(shared, codeSpec(), KEY), "code from a");
        EXPECT_EQ(storedText(shared, codeSpec(), otherKey), "code from b");
    }
}

TEST(TestUnifiedCache, PrewarmFillsL1FromL2WithinItsModesAndCaps)
{
    Harness harness;
    const auto source = harness.addSource("test://l2");
    seed(source, codeSpec(), KEY, "code object");
    seed(source, recordSpec(), KEY, "record");
    NamespaceSpec memoryOnly;
    memoryOnly.name = "plugins/test/memory";
    seed(source, memoryOnly, KEY, "not for L1");
    harness.config.namespaceModes = {{"plugins/test/memory", NamespaceMode::MEMORY}};
    auto cache = harness.makeCache();

    MaintenanceReport report;
    ASSERT_EQ(cache->prewarm("", {"plugins/test/code", "selection", "plugins/test/memory"}, report)
                  .status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 2U);
    EXPECT_EQ(storedText(harness.l1, codeSpec(), KEY), "code object");
    EXPECT_EQ(storedText(harness.l1, recordSpec(), KEY), "record");
    EXPECT_EQ(storedText(harness.l1, memoryOnly, KEY), "<miss>");

    auto reader = harness.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "code object");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL1, 1U);
}

TEST(TestUnifiedCache, PrewarmKeepsCodeOutOfL1WhereItMayNotBe)
{
    Harness harness;
    harness.placement.codeAllowed = false;
    const auto source = harness.addSource("test://l2");
    seed(source, codeSpec(), KEY, "code object");
    seed(source, recordSpec(), KEY, "record");
    auto cache = harness.makeCache();
    cache->registerNamespace(codeSpec());
    cache->registerNamespace(recordSpec());

    MaintenanceReport report;
    ASSERT_EQ(cache->prewarm("test://l2", {}, report).status, MaintenanceStatus::OK);
    EXPECT_EQ(storedText(harness.l1, codeSpec(), KEY), "<miss>");
    EXPECT_EQ(storedText(harness.l1, recordSpec(), KEY), "record");
}

TEST(TestUnifiedCache, PrewarmPrunesL1ToItsCaps)
{
    Harness harness;
    harness.config.maxEntries = 4;
    const auto source = harness.addSource("test://l2");
    for(int i = 0; i < 10; ++i)
    {
        seed(source, codeSpec(), bytesOf("key" + std::to_string(i)), "value");
    }
    MaintenanceReport report;
    ASSERT_EQ(harness.makeCache()->prewarm("", {"plugins/test/code"}, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 10U);
    StoreUsage usage;
    ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.rotatingEntries + usage.pinnedEntries, 4U);
}

TEST(TestUnifiedCache, ExportedPackagesImportWholeAndOnlyOnce)
{
    const ScopedDirectory directory;
    const auto package = directory.path / "cache.hdnp";
    Harness harness;
    seed(harness.l1, codeSpec(), KEY, "code object");
    seed(harness.l1, recordSpec(), KEY, "record");
    const auto destination = addStore(harness, "test://imported");
    auto cache = harness.makeCache();

    MaintenanceReport report;
    ASSERT_EQ(
        cache->exportPackage("", package, BOTH_NAMESPACES, "hipdnn-version=test\n", report).status,
        MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 2U);

    ASSERT_EQ(cache->importPackage(package, "test://imported", report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 2U);
    EXPECT_EQ(storedText(destination, codeSpec(), KEY), "code object");
    EXPECT_EQ(storedText(destination, recordSpec(), KEY), "record");

    ASSERT_EQ(cache->importPackage(package, "test://imported", report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 0U);
    EXPECT_EQ(report.skipped, 2U);
}

// Local-only namespaces never cross between stores (§8.5): a registered one, and the core's
// own file-digest memo, which a maintenance-only process never registers.

const std::vector<std::string> WITH_LOCAL_ONLY{
    "identity/files", "plugins/test/local", "plugins/test/code"};

/// Seeds @p store with a registered local-only entry, a file digest and an ordinary entry.
void seedWithLocalOnly(const std::shared_ptr<ICacheStore>& store)
{
    seed(store, localOnlySpec(), KEY, "this node's");
    seed(store, fileDigestSpec(), KEY, "a digest");
    seed(store, codeSpec(), KEY, "code object");
}

/// Expects @p store to hold the ordinary entry and nothing local-only.
void expectOnlyTheOrdinaryEntry(const std::shared_ptr<ICacheStore>& store)
{
    EXPECT_EQ(entryCount(store, "plugins/test/local"), 0U);
    EXPECT_EQ(entryCount(store, "identity/files"), 0U);
    EXPECT_EQ(storedText(store, codeSpec(), KEY), "code object");
}

TEST(TestUnifiedCache, PublishAndMergeNeverCopyLocalOnlyNamespaces)
{
    Harness harness;
    const auto staging = addStore(harness, "test://staging");
    const auto published = addStore(harness, "test://published");
    const auto merged = addStore(harness, "test://merged");
    seedWithLocalOnly(harness.l1);
    seedWithLocalOnly(staging);
    auto cache = harness.makeCache();
    cache->registerNamespace(localOnlySpec());

    MaintenanceReport report;
    ASSERT_EQ(cache->publish("", "test://published", WITH_LOCAL_ONLY, false, report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(report.failed, 0U);
    expectOnlyTheOrdinaryEntry(published);

    ASSERT_EQ(
        cache->mergeSources({"test://staging"}, "test://merged", WITH_LOCAL_ONLY, report).status,
        MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(report.failed, 0U);
    expectOnlyTheOrdinaryEntry(merged);
}

TEST(TestUnifiedCache, PrewarmNeverReadsLocalOnlyNamespaces)
{
    Harness harness;
    const std::string url = "test://l2";
    seedWithLocalOnly(harness.addSource(url));
    // Count reads under the source itself: prewarm opens the source for the call and drops
    // it afterwards, so the per-open wrapper the harness records does not outlive the call.
    const auto counted = std::make_shared<SharedStore>(harness.sources[url], StoreFaults{});
    harness.sources[url] = counted;
    auto cache = harness.makeCache();
    cache->registerNamespace(localOnlySpec());

    MaintenanceReport report;
    ASSERT_EQ(cache->prewarm(url, WITH_LOCAL_ONLY, report).status, MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(report.failed, 0U);
    expectOnlyTheOrdinaryEntry(harness.l1);
    EXPECT_EQ(counted->gets.load(), 1) << "a local-only entry was read from L2";
}

/// Writes the package layout CacheMaintenance.cpp reads, holding @p entries: a package that a
/// build exporting local-only namespaces could have written.
void writePackage(const std::filesystem::path& path,
                  const std::vector<std::vector<uint8_t>>& entries)
{
    // Magic, format version 1, and an empty header.
    std::vector<uint8_t> bytes{'H', 'D', 'N', 'P', 1, 0, 0, 0, 0, 0};
    const auto append = [&](uint64_t value, size_t size) {
        for(size_t i = 0; i < size; ++i)
        {
            bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
        }
    };
    for(const auto& framed : entries)
    {
        append(framed.size(), 4);
        bytes.insert(bytes.end(), framed.begin(), framed.end());
    }
    append(0, 4);
    append(entries.size(), 8);
    hipdnn_data_sdk::utilities::Sha256 hasher;
    hasher.update(bytes.data(), bytes.size());
    const auto checksum = hasher.finish();
    bytes.insert(bytes.end(), checksum.begin(), checksum.end());
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(out.good());
}

TEST(TestUnifiedCache, PackagesNeverCarryLocalOnlyNamespaces)
{
    const ScopedDirectory directory;
    const auto exported = directory.path / "exported.hdnp";
    const auto foreign = directory.path / "foreign.hdnp";
    Harness harness;
    seedWithLocalOnly(harness.l1);
    const auto fromExport = addStore(harness, "test://from-export");
    const auto fromForeign = addStore(harness, "test://from-foreign");
    auto cache = harness.makeCache();
    cache->registerNamespace(localOnlySpec());

    MaintenanceReport report;
    ASSERT_EQ(cache->exportPackage("", exported, WITH_LOCAL_ONLY, "", report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(report.failed, 0U);
    ASSERT_EQ(cache->importPackage(exported, "test://from-export", report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    expectOnlyTheOrdinaryEntry(fromExport);

    // A package that does carry them imports only the ordinary entry.
    std::vector<std::vector<uint8_t>> entries;
    for(const auto& spec : {localOnlySpec(), fileDigestSpec(), codeSpec()})
    {
        std::vector<uint8_t> framed;
        ASSERT_EQ(harness.l1->get(addressOf(spec, KEY), framed), StoreStatus::OK);
        entries.push_back(std::move(framed));
    }
    writePackage(foreign, entries);
    ASSERT_EQ(cache->importPackage(foreign, "test://from-foreign", report).status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.added, 1U);
    EXPECT_EQ(report.failed, 0U);
    expectOnlyTheOrdinaryEntry(fromForeign);
}

TEST(TestUnifiedCache, ADamagedPackageAddsNothing)
{
    const ScopedDirectory directory;
    const auto package = directory.path / "cache.hdnp";
    Harness harness;
    for(int i = 0; i < 4; ++i)
    {
        seed(harness.l1, codeSpec(), bytesOf("key" + std::to_string(i)), "value");
    }
    auto cache = harness.makeCache();
    MaintenanceReport report;
    ASSERT_EQ(cache->exportPackage("", package, {"plugins/test/code"}, "", report).status,
              MaintenanceStatus::OK);
    std::vector<char> bytes;
    {
        std::ifstream in(package, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ASSERT_GT(bytes.size(), 100U);

    const auto write = [&package](const std::vector<char>& content) {
        std::ofstream out(package, std::ios::binary | std::ios::trunc);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    };
    // A flipped byte in the last entry: the entries before it are whole, and still none is
    // added.
    auto flipped = bytes;
    const auto inLastEntry = flipped.size() - 60;
    flipped[inLastEntry] = static_cast<char>(flipped[inLastEntry] ^ 0x01);
    const auto truncated = std::vector<char>(bytes.begin(), bytes.end() - 10);
    for(const auto& damaged : {flipped, truncated, std::vector<char>{'n', 'o', 'p', 'e'}})
    {
        write(damaged);
        const auto destination = addStore(harness, "test://imported");
        EXPECT_EQ(cache->importPackage(package, "test://imported", report).status,
                  MaintenanceStatus::BAD_ARGUMENT);
        EXPECT_EQ(entryCount(destination, "plugins/test/code"), 0U);
    }
    EXPECT_EQ(
        cache->importPackage(directory.path / "missing.hdnp", "test://imported", report).status,
        MaintenanceStatus::BAD_ARGUMENT);
}

TEST(TestUnifiedCache, PruneTrimsAStoreToTheGivenLimits)
{
    Harness harness;
    const auto shared = addStore(harness, "test://shared");
    for(int i = 0; i < 10; ++i)
    {
        seed(shared, codeSpec(), bytesOf("key" + std::to_string(i)), "value");
        seed(harness.l1, codeSpec(), bytesOf("key" + std::to_string(i)), "value");
    }
    auto cache = harness.makeCache();
    MaintenanceReport report;
    ASSERT_EQ(cache->prune("test://shared", 0, 4, report).status, MaintenanceStatus::OK);
    EXPECT_EQ(report.removedEntries, 6U);
    EXPECT_EQ(entryCount(shared, "plugins/test/code"), 4U);

    ASSERT_EQ(cache->prune("", 0, 3, report).status, MaintenanceStatus::OK);
    EXPECT_EQ(entryCount(harness.l1, "plugins/test/code"), 3U);
}

TEST(TestUnifiedCache, PublishPreservesNewerBuildUnsupportedFlagsAtDestination)
{
    Harness harness;
    const auto destination = addStore(harness, "test://shared");
    const auto spec = codeSpec();
    seed(destination, spec, KEY, "newer compressed entry");

    const auto address = addressOf(spec, KEY);
    std::vector<uint8_t> newerFramed;
    ASSERT_EQ(destination->get(address, newerFramed), StoreStatus::OK);
    constexpr size_t FLAGS_OFFSET = 6;
    newerFramed[FLAGS_OFFSET] = static_cast<uint8_t>(newerFramed[FLAGS_OFFSET] | (1U << 3U));
    constexpr size_t CHECKSUM_BYTES = std::tuple_size_v<Sha256Digest>;
    const auto checksum = hipdnn_data_sdk::utilities::sha256(newerFramed.data(),
                                                             newerFramed.size() - CHECKSUM_BYTES);
    std::copy(checksum.begin(), checksum.end(), newerFramed.end() - CHECKSUM_BYTES);
    ASSERT_EQ(destination->put(address, newerFramed, PutMode::REPLACE), StoreStatus::OK);

    seed(harness.l1, codeSpec(), KEY, "older uncompressed entry");
    MaintenanceReport report;
    ASSERT_EQ(harness.makeCache()
                  ->publish("", "test://shared", {"plugins/test/code"}, false, report)
                  .status,
              MaintenanceStatus::OK);
    EXPECT_EQ(report.skipped, 1U);
    EXPECT_EQ(report.added, 0U);
    EXPECT_EQ(report.conflicts, 0U);
    std::vector<uint8_t> after;
    ASSERT_EQ(destination->get(address, after), StoreStatus::OK);
    EXPECT_EQ(after, newerFramed);
}

TEST(TestUnifiedCache, LocalOnlyNamespacesStayInMemoryUnderStoreUrl)
{
    Harness harness;
    harness.config.storeUrl = "test://networked-l1";
    harness.placement.l1Root.reset();
    harness.placement.storeUrl = harness.config.storeUrl;
    harness.placement.l1Kind = FilesystemKind::SHARED;

    NamespaceSpec localSpec;
    localSpec.name = "identity/files";
    localSpec.localOnly = true;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(localSpec, KEY, bytesOf("digest")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(entryCount(harness.l1, "identity/files"), 0U);
    EXPECT_EQ(textOf(cache->get(localSpec, KEY)), "digest");
}

#if defined(__linux__)
TEST(TestUnifiedCache, PublishMakesANewFileDestinationReadableByItsGroup)
{
    const ScopedDirectory directory;
    const auto team = directory.path / "team cache";
    Harness harness;
    harness.realSources = openSharedSource;
    seed(harness.l1, codeSpec(), KEY, "code object");

    const auto oldMask = ::umask(077);
    MaintenanceReport report;
    const auto result
        = harness.makeCache()->publish("", team.u8string(), {"plugins/test/code"}, false, report);
    ::umask(oldMask);
    ASSERT_EQ(result.status, MaintenanceStatus::OK) << result.message;
    ASSERT_EQ(report.added, 1U);

    using std::filesystem::perms;
    const auto groupRead = perms::group_read;
    for(const auto& entry : std::filesystem::recursive_directory_iterator(team))
    {
        const auto permissions = entry.status().permissions();
        EXPECT_NE(permissions & groupRead, perms::none) << entry.path();
        if(entry.is_directory())
        {
            EXPECT_NE(permissions & perms::group_exec, perms::none) << entry.path();
        }
    }
    EXPECT_NE(std::filesystem::status(team).permissions() & groupRead, perms::none);
}
#endif

TEST(TestUnifiedCache, PluginStoreServesL2ReadsWriterAllAndPublishWithoutPostgres)
{
    const auto fixtureDir
        = (hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
           / hipdnn_backend::plugin_constants::getTestPluginDefaultDir() / "cache_store_fixture")
              .u8string();
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter pluginEnv(
        "HIPDNN_CACHE_PLUGIN_DIR", fixtureDir);

    // Node 1 writes to L2 (`testmem-alias://`) in `all` writer mode via hipdnnCachePluginOpen.
    Harness writerNode;
    writerNode.realSources = openSharedSource;
    writerNode.config.l2Sources = {"testmem-alias://l2-plugin-demo"};
    writerNode.config.l2Writer = L2WriterMode::ALL;
    auto writer = writerNode.makeCache();
    EXPECT_EQ(writer->put(codeSpec(), KEY, bytesOf("plugin-l2-code")), CacheWrite::STORED);
    EXPECT_EQ(writer->counters("plugins/test/code").writesL2, 1U);
    EXPECT_TRUE(writer->info().l2WriterRefusal.empty());

    // Node 2 reads through the minimal read-only `testro://` scheme (only get + release populated)
    // into a node-local FileCacheStore L1.
    const ScopedDirectory l1Dir;
    Harness readerNode;
    FileStoreOptions fileOptions;
    fileOptions.root = l1Dir.path;
    readerNode.l1 = std::make_shared<FileCacheStore>(fileOptions);
    readerNode.realSources = openSharedSource;
    readerNode.config.l2Sources = {"testro://l2-plugin-demo"};
    auto reader = readerNode.makeCache();
    EXPECT_EQ(textOf(reader->get(codeSpec(), KEY)), "plugin-l2-code");
    EXPECT_EQ(reader->counters("plugins/test/code").hitsL2, 1U);

    // Maintenance `publish` also writes into a plugin-backed store URL.
    MaintenanceReport report;
    const auto pub = reader->publish(
        "", "testmem-alias://l2-published-demo", {"plugins/test/code"}, false, report);
    ASSERT_EQ(pub.status, MaintenanceStatus::OK) << pub.message;
    EXPECT_EQ(report.added, 1U);
}

} // namespace
} // namespace hipdnn_backend::cache
