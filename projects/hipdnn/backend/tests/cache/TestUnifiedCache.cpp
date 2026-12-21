// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "ScopedBackendWarningCapture.hpp"
#include "cache/MemoryCacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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
    /// What the store's failureDetail() reports.
    std::string failureDetail;
};

/// Forwards to a shared store, so two caches (two "processes") can share one L1, and records
/// which operations the core used.
class SharedStore final : public ICacheStore
{
public:
    SharedStore(std::shared_ptr<ICacheStore> inner, StoreFaults faults)
        : _inner(std::move(inner))
        , _faults(std::move(faults))
    {
    }

    std::string describe() const override
    {
        return "shared test store";
    }
    std::string failureDetail() const override
    {
        return _faults.failureDetail;
    }
    StoreCapabilities capabilities() const override
    {
        auto capabilities = _inner->capabilities();
        capabilities.atomicMerge = capabilities.atomicMerge && !_faults.noAtomicMerge;
        return capabilities;
    }
    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
    {
        ++gets;
        return _faults.failEverything || _faults.failGets ? StoreStatus::FAILED
                                                          : _inner->get(address, out);
    }
    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
    {
        ++puts;
        if(_faults.noIfAbsent && mode == PutMode::IF_ABSENT)
        {
            return StoreStatus::UNSUPPORTED;
        }
        return _faults.failEverything ? StoreStatus::FAILED : _inner->put(address, framed, mode);
    }
    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
    {
        if(_faults.noAtomicMerge)
        {
            return StoreStatus::UNSUPPORTED;
        }
        return _faults.failEverything ? StoreStatus::FAILED : _inner->merge(address, resolve);
    }
    StoreStatus remove(const CacheAddress& address) override
    {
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
    std::atomic<int> prunes{0};
    std::atomic<int> touches{0};
    std::atomic<int> usages{0};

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
            [this](const std::filesystem::path&, bool, bool relocated) {
                const std::lock_guard<std::mutex> lock(preparedMutex);
                preparedRelocated.push_back(relocated);
                return rootState;
            },
            tuning);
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

TEST(TestUnifiedCache, FailureWarningsSayWhyTheStoreFailed)
{
    Harness harness;
    harness.faults.failEverything = true;
    harness.faults.failureDetail = "replaceFile failed with system error 32";
    auto cache = harness.makeCache();
    const RecordMergeRule keepIncoming
        = [](const std::optional<ConstBytes>& /*existing*/,
             ConstBytes incoming) -> std::optional<std::vector<uint8_t>> {
        return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
    };
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const test_utilities::ScopedBackendWarningCapture capture;

    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("v")), CacheWrite::FAILED);
    EXPECT_EQ(cache->merge(recordSpec(), KEY, bytesOf("r"), keepIncoming), CacheWrite::FAILED);
    EXPECT_FALSE(cache->get(codeSpec(), bytesOf("unseen")).has_value());

    const auto logs = recorder.getRecordedLogsAsString();
    for(const char* action : {"writing", "merging into", "reading"})
    {
        const auto expected
            = std::string(action)
              + " shared test store failed (replaceFile failed with system error 32)";
        EXPECT_NE(logs.find(expected), std::string::npos) << expected << "\n" << logs;
    }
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
    harness.config.verify = true;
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

TEST(TestUnifiedCache, InfoReportsPlacementAndLimits)
{
    Harness harness;
    harness.placement.warnings = {"moved the cache"};
    auto cache = harness.makeCache();
    cache->put(codeSpec(), KEY, bytesOf("v"));
    const auto info = cache->info();
    EXPECT_EQ(info.configuredRoot, std::filesystem::path("/test/root"));
    ASSERT_TRUE(info.l1Root.has_value());
    EXPECT_TRUE(info.storeOpened);
    EXPECT_TRUE(info.codeAllowed);
    EXPECT_EQ(info.placementSummary, "test placement");
    EXPECT_EQ(info.placementWarnings.size(), 1U);
    EXPECT_EQ(info.maxBytes, CacheLimitDefaults::MAX_BYTES);
    EXPECT_EQ(info.maxEntries, CacheLimitDefaults::MAX_ENTRIES);
    EXPECT_EQ(cache->counters("plugins/test/code").writes, 1U);
}

TEST(TestUnifiedCache, EmptyNegativeEntriesAreBoundedByTheL0EntryCap)
{
    // Empty values used to cost nothing against the L0 byte budget, so negative entries could
    // grow process memory without bound.
    Harness harness;
    harness.config.persistenceDisabled = true;
    harness.tuning.l0MaxEntries = 64;
    auto cache = harness.makeCache();
    const auto keyFor = [](uint64_t i) { return bytesOf("negative " + std::to_string(i)); };
    const std::vector<uint8_t> empty;
    for(uint64_t i = 0; i <= harness.tuning.l0MaxEntries; ++i)
    {
        cache->put(codeSpec(), keyFor(i), empty, CACHE_ENTRY_NEGATIVE);
    }
    // One past the cap: the least recently used entry made room.
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(0)).has_value());
    EXPECT_TRUE(cache->get(codeSpec(), keyFor(1)).has_value());
    const auto newest = cache->get(codeSpec(), keyFor(harness.tuning.l0MaxEntries));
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

TEST(TestUnifiedCache, ConfiguredL0CapsBoundProcessMemoryAndZeroKeepsNothing)
{
    Harness harness;
    harness.config.persistenceDisabled = true;
    harness.config.l0MaxEntries = 2;
    auto cache = harness.makeCache();
    const auto keyFor = [](int i) { return bytesOf("key" + std::to_string(i)); };
    for(int i = 0; i < 3; ++i)
    {
        ASSERT_EQ(cache->put(codeSpec(), keyFor(i), bytesOf("v")), CacheWrite::MEMORY_ONLY);
    }
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(0)).has_value()) << "the oldest entry made room";
    EXPECT_TRUE(cache->get(codeSpec(), keyFor(2)).has_value());

    // Lowered to zero bytes, L0 empties at the next insertion and keeps nothing after it.
    harness.config.l0MaxBytes = 0;
    cache->put(codeSpec(), keyFor(3), bytesOf("v"));
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(2)).has_value());
    EXPECT_FALSE(cache->get(codeSpec(), keyFor(3)).has_value());
}

TEST(TestUnifiedCache, ConfiguredPinnedReservesReplaceTheDefaultShareUpToTheCaps)
{
    struct Case
    {
        uint64_t pinnedBytes;
        uint64_t pinnedEntries;
        uint64_t expectedBytes;
        uint64_t expectedEntries;
    };
    // Caps of 1 GiB and 4 entries; a reserve above a cap is the whole cap.
    for(const auto& c :
        {Case{32ULL << 20U, 3, 32ULL << 20U, 3}, Case{8ULL << 30U, 10, 1ULL << 30U, 4}})
    {
        Harness harness;
        harness.config.maxBytes = 1ULL << 30U;
        harness.config.maxEntries = 4;
        harness.config.pinnedMaxBytes = c.pinnedBytes;
        harness.config.pinnedMaxEntries = c.pinnedEntries;
        auto cache = harness.makeCache();
        for(int i = 0; i < 5; ++i)
        {
            cache->put(codeSpec(), bytesOf("key" + std::to_string(i)), bytesOf("value"));
        }
        ASSERT_EQ(harness.lastStore->prunes.load(), 1) << c.pinnedBytes;
        const auto target = harness.lastStore->lastPruneTarget();
        EXPECT_EQ(target.pinnedMaxBytes, c.expectedBytes) << c.pinnedBytes;
        EXPECT_EQ(target.pinnedMaxEntries, c.expectedEntries) << c.pinnedBytes;
    }
}

TEST(TestUnifiedCache, ConfiguredEntryLimitsReplaceTheDefaults)
{
    Harness harness;
    harness.config.maxCodeEntryBytes = 4;
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), KEY, bytesOf("too large")), CacheWrite::SKIPPED);
    EXPECT_EQ(cache->counters(codeSpec().name).oversize, 1U);

    // One byte over the 1 MiB record default is refused, and stored once the limit is raised.
    const std::vector<uint8_t> record((1U << 20U) + 1U, 0x5A);
    EXPECT_EQ(cache->put(recordSpec(), KEY, record), CacheWrite::SKIPPED);
    harness.config.maxRecordEntryBytes = 2U << 20U;
    EXPECT_EQ(cache->put(recordSpec(), KEY, record), CacheWrite::STORED);
    const auto reread = harness.makeCache()->get(recordSpec(), KEY);
    ASSERT_TRUE(reread.has_value());
    EXPECT_EQ(reread->bytes->size(), record.size());
}

TEST(TestUnifiedCache, TheFreeSpaceFloorIsConfigurable)
{
    Harness harness;
    std::uintmax_t available = 5;
    harness.tuning.freeSpace = [&available](const std::filesystem::path&) {
        return std::optional<std::filesystem::space_info>(
            std::filesystem::space_info{100, available, available});
    };
    auto cache = harness.makeCache();
    EXPECT_EQ(cache->put(codeSpec(), bytesOf("a"), bytesOf("v")), CacheWrite::MEMORY_ONLY)
        << "5 % free is below the default 10 % floor";

    harness.config.minFreePercent = 5;
    EXPECT_EQ(cache->put(codeSpec(), bytesOf("b"), bytesOf("v")), CacheWrite::STORED);

    // A floor of zero never checks, even on a full filesystem.
    available = 0;
    harness.config.minFreePercent = 0;
    EXPECT_EQ(cache->put(codeSpec(), bytesOf("c"), bytesOf("v")), CacheWrite::STORED);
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

TEST(TestUnifiedCache, PreparedRelocatedRootIsRecheckedBeforeReadWriteMergeAndTouch)
{
    for(const auto state : {DirectoryState::NOT_PRIVATE, DirectoryState::MISSING})
    {
        Harness harness;
        harness.placement.relocated = true;
        auto writer = harness.makeCache();
        ASSERT_EQ(writer->put(codeSpec(), KEY, bytesOf("cached")), CacheWrite::STORED);
        auto* store = harness.lastStore;
        auto reader = harness.makeCache();
        ASSERT_TRUE(reader->info().storeOpened);
        auto* readStore = harness.lastStore;
        auto merger = harness.makeCache();
        ASSERT_TRUE(merger->info().storeOpened);
        auto updater = harness.makeCache();
        ASSERT_TRUE(updater->info().storeOpened);

        harness.relocatedReadState = state;
        harness.now += harness.tuning.l1TouchInterval;
        EXPECT_EQ(textOf(writer->get(codeSpec(), KEY)), "cached");
        EXPECT_EQ(store->touches.load(), 0);
        EXPECT_FALSE(reader->get(codeSpec(), KEY));
        EXPECT_EQ(readStore->gets.load(), 0);
        EXPECT_EQ(merger->merge(recordSpec(), KEY, bytesOf("x"), appendRule()),
                  CacheWrite::MEMORY_ONLY);
        EXPECT_EQ(updater->put(codeSpec(), bytesOf("new"), bytesOf("new")),
                  CacheWrite::MEMORY_ONLY);
        // A new directory at that path must not revive any of these stores.
        harness.relocatedReadState = DirectoryState::DIRECTORY;
        for(auto* cache : {writer.get(), reader.get(), merger.get(), updater.get()})
        {
            EXPECT_FALSE(cache->info().storeOpened);
        }
    }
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

TEST(TestUnifiedCache, ConcurrentMemoryOnlyIfAbsentKeepsExactlyOneWriter)
{
    Harness harness;
    harness.config.persistenceDisabled = true;
    auto cache = harness.makeCache();
    const auto spec = recordSpec();
    // Create the store before the workers start: the harness's lastStore is test-only state.
    ASSERT_FALSE(cache->get(spec, KEY));
    constexpr size_t WRITERS = 8;
    std::atomic<size_t> ready{0};
    std::vector<std::thread> threads;
    threads.reserve(WRITERS);
    std::vector<CacheWrite> results(WRITERS);
    for(size_t i = 0; i < WRITERS; ++i)
    {
        threads.emplace_back([&, i] {
            const auto value = bytesOf(std::to_string(i));
            ++ready;
            while(ready.load() < WRITERS)
            {
                std::this_thread::yield();
            }
            results[i] = cache->put(spec, KEY, value, 0, PutMode::IF_ABSENT);
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
    const auto winner = textOf(cache->get(spec, KEY));
    int inserted = 0;
    for(size_t i = 0; i < WRITERS; ++i)
    {
        if(results[i] == CacheWrite::MEMORY_ONLY)
        {
            ++inserted;
            EXPECT_EQ(winner, std::to_string(i));
        }
        else
        {
            EXPECT_EQ(results[i], CacheWrite::KEPT_EXISTING);
        }
    }
    EXPECT_EQ(inserted, 1);
    harness.config.maxRecordEntryBytes = 1;
    EXPECT_EQ(cache->put(spec, KEY, bytesOf("oversize"), 0, PutMode::IF_ABSENT),
              CacheWrite::SKIPPED);
    EXPECT_EQ(textOf(cache->get(spec, KEY)), winner);
}

TEST(TestUnifiedCache, IfAbsentFallbackRechecksTheWinnerAfterL1Access)
{
    Harness harness;
    harness.faults.noIfAbsent = true;
    const auto spec = recordSpec();
    std::unique_ptr<UnifiedCache> cache;
    // Force another writer between the first L0 lookup and the fallback insertion. The
    // second put skips the space check because the next check has already been scheduled.
    harness.tuning.freeSpace = [&](const std::filesystem::path&) {
        EXPECT_EQ(cache->put(spec, KEY, bytesOf("winner"), 0, PutMode::IF_ABSENT),
                  CacheWrite::MEMORY_ONLY);
        return std::nullopt;
    };
    cache = harness.makeCache();
    EXPECT_EQ(cache->put(spec, KEY, bytesOf("loser"), 0, PutMode::IF_ABSENT),
              CacheWrite::KEPT_EXISTING);
    EXPECT_EQ(textOf(cache->get(spec, KEY)), "winner");
}

TEST(TestUnifiedCache, LosingReplaceableWriterNeverMemoizesItsOwnValueOnFailedReadback)
{
    Harness harness;
    const auto spec = recordSpec();
    ASSERT_EQ(harness.makeCache()->put(spec, KEY, bytesOf("winner")), CacheWrite::STORED);
    harness.faults.failGets = true;
    auto peer = harness.makeCache();
    EXPECT_EQ(peer->put(spec, KEY, bytesOf("loser"), 0, PutMode::IF_ABSENT),
              CacheWrite::KEPT_EXISTING);
    EXPECT_FALSE(peer->get(spec, KEY));
}

TEST(TestUnifiedCache, LocalFileIdentitiesNeverCrossNodesEvenWhenSharedL1IsForced)
{
    Harness harness;
    auto spec = recordSpec();
    spec.name = "identity/files";
    spec.localOnly = true;
    // Seed the shared tree with an older writer's entry for the same file metadata.
    ASSERT_EQ(harness.makeCache()->put(spec, KEY, bytesOf("foreign")), CacheWrite::STORED);
    harness.placement.l1Kind = FilesystemKind::SHARED;
    auto first = harness.makeCache();
    EXPECT_FALSE(first->get(spec, KEY));
    EXPECT_EQ(first->put(spec, KEY, bytesOf("local")), CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(textOf(first->get(spec, KEY)), "local");
    EXPECT_EQ(harness.lastStore->gets.load(), 0);
    EXPECT_EQ(harness.lastStore->puts.load(), 0);
    EXPECT_FALSE(harness.makeCache()->get(spec, KEY));

    // A genuinely node-local destination after relocation remains eligible for L1.
    harness.placement.relocated = true;
    harness.placement.l1Kind = FilesystemKind::RAM;
    harness.l1 = std::make_shared<MemoryCacheStore>();
    ASSERT_EQ(harness.makeCache()->put(spec, KEY, bytesOf("digest")), CacheWrite::STORED);
    EXPECT_EQ(textOf(harness.makeCache()->get(spec, KEY)), "digest");
}

TEST(TestUnifiedCache, PluginOpenBacksOffAndRecoversWithoutLosingProcessMemory)
{
    CacheConfig config;
    config.storeUrl = "testmem://host/bucket";
    CacheTuning tuning;
    auto now = std::chrono::steady_clock::time_point{};
    tuning.clock = [&] { return now; };
    unsigned attempts = 0;
    UnifiedCache cache([&] { return config; },
                       [](const CacheConfig& cfg) { return defaultPlacement(cfg, false); },
                       [&](const Placement&) -> std::unique_ptr<ICacheStore> {
                           ++attempts;
                           // A synchronous plugin diagnostic can query configuration during open.
                           EXPECT_FALSE(cache.info().storeOpened);
                           if(attempts == 1)
                           {
                               throw std::runtime_error("transient open failure");
                           }
                           if(attempts == 2)
                           {
                               return nullptr;
                           }
                           return std::make_unique<MemoryCacheStore>();
                       },
                       {},
                       tuning);
    EXPECT_EQ(cache.put(codeSpec(), KEY, bytesOf("memo")), CacheWrite::MEMORY_ONLY);
    EXPECT_FALSE(cache.info().storeOpened);
    EXPECT_EQ(attempts, 1U);
    now += std::chrono::seconds(1);
    EXPECT_EQ(textOf(cache.get(codeSpec(), KEY)), "memo");
    EXPECT_EQ(attempts, 2U);
    now += std::chrono::seconds(1);
    EXPECT_FALSE(cache.info().storeOpened);
    EXPECT_EQ(attempts, 2U);
    now += std::chrono::seconds(1);
    EXPECT_EQ(cache.put(codeSpec(), bytesOf("new"), bytesOf("value")), CacheWrite::STORED);
    EXPECT_TRUE(cache.info().storeOpened);
    EXPECT_EQ(textOf(cache.get(codeSpec(), KEY)), "memo");
    EXPECT_EQ(attempts, 3U);
}

TEST(TestUnifiedCache, PluginOpenBackoffStopsGrowingAtFiveMinutes)
{
    CacheConfig config;
    config.storeUrl = "testmem://offline/bucket";
    auto now = std::chrono::steady_clock::time_point{};
    CacheTuning tuning;
    tuning.clock = [&] { return now; };
    int opens = 0;
    UnifiedCache cache([&] { return config; },
                       [](const CacheConfig& cfg) { return defaultPlacement(cfg, false); },
                       [&](const Placement&) -> std::unique_ptr<ICacheStore> {
                           ++opens;
                           return nullptr;
                       },
                       {},
                       tuning);
    EXPECT_FALSE(cache.info().storeOpened);
    int expectedOpens = 1;
    for(const int seconds : {1, 2, 4, 8, 16, 32, 64, 128, 256, 300, 300})
    {
        now += std::chrono::seconds(seconds) - std::chrono::milliseconds(1);
        EXPECT_FALSE(cache.get(recordSpec(), KEY));
        EXPECT_EQ(opens, expectedOpens);
        now += std::chrono::milliseconds(1);
        EXPECT_FALSE(cache.get(recordSpec(), KEY));
        ++expectedOpens;
        EXPECT_EQ(opens, expectedOpens);
    }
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
    EXPECT_EQ(harness.lastStore->usages.load(), 0) << "no per-rank NFS tree scans";
    EXPECT_EQ(harness.lastStore->prunes.load(), 0);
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

TEST(TestUnifiedCache, InfoEnforcesRelocatedRootGuardWithoutScanningUsage)
{
    Harness harness;
    harness.placement.relocated = true;
    harness.relocatedReadState = DirectoryState::NOT_A_DIRECTORY;
    auto tainted = harness.makeCache();

    ASSERT_EQ(harness.l1->put({"plugins/test/code", Sha256Digest{}, false},
                              bytesOf("preexisting"),
                              PutMode::REPLACE),
              StoreStatus::OK);

    const auto beforeInfo = tainted->info();
    EXPECT_FALSE(beforeInfo.storeOpened);
    EXPECT_FALSE(beforeInfo.codeAllowed);
    EXPECT_EQ(harness.lastStore->usages.load(), 0);

    // Metadata-only info() does not invoke store->usage() on a healthy store either.
    Harness healthy;
    auto healthyCache = healthy.makeCache();
    ASSERT_EQ(healthyCache->put(codeSpec(), bytesOf("k1"), bytesOf("v1")), CacheWrite::STORED);
    const auto usagesBefore = healthy.lastStore->usages.load();
    const auto cfgInfo = healthyCache->info();
    EXPECT_TRUE(cfgInfo.storeOpened);
    EXPECT_EQ(healthy.lastStore->usages.load(), usagesBefore);
}

TEST(TestUnifiedCache, NetworkedStoreDisallowsCodeUnderSecureExecution)
{
    CacheConfig cfg;
    cfg.storeUrl = "testmem://alice:s3cr3t@host/bucket";

    const auto normalPlacement = defaultPlacement(cfg, /*secureExecution=*/false);
    EXPECT_FALSE(normalPlacement.l1Root.has_value());
    EXPECT_EQ(normalPlacement.storeUrl, cfg.storeUrl);
    EXPECT_EQ(normalPlacement.l1Kind, FilesystemKind::SHARED);
    EXPECT_TRUE(normalPlacement.codeAllowed);
    EXPECT_NE(normalPlacement.summary.find("alice:***@host/bucket"), std::string::npos);
    EXPECT_EQ(normalPlacement.summary.find("s3cr3t"), std::string::npos);

    const auto securePlacement = defaultPlacement(cfg, /*secureExecution=*/true);
    EXPECT_FALSE(securePlacement.l1Root.has_value());
    EXPECT_EQ(securePlacement.storeUrl, cfg.storeUrl);
    EXPECT_EQ(securePlacement.l1Kind, FilesystemKind::SHARED);
    EXPECT_FALSE(securePlacement.codeAllowed);
    EXPECT_NE(securePlacement.summary.find("alice:***@host/bucket"), std::string::npos);
    EXPECT_EQ(securePlacement.summary.find("s3cr3t"), std::string::npos);
    EXPECT_NE(securePlacement.summary.find("secure execution"), std::string::npos);

    const auto backing = std::make_shared<MemoryCacheStore>();
    SharedStore* lastStore = nullptr;
    UnifiedCache secureCache(
        [cfg] { return cfg; },
        [](const CacheConfig& c) { return defaultPlacement(c, /*secureExecution=*/true); },
        [&backing, &lastStore](const Placement&) {
            auto store = std::make_unique<SharedStore>(backing, StoreFaults{});
            lastStore = store.get();
            return std::unique_ptr<ICacheStore>(std::move(store));
        },
        [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; });

    EXPECT_EQ(secureCache.put(codeSpec(), KEY, bytesOf("hsaco")), CacheWrite::MEMORY_ONLY);
    ASSERT_NE(lastStore, nullptr);
    EXPECT_EQ(lastStore->puts.load(), 0);
    EXPECT_EQ(textOf(secureCache.get(codeSpec(), KEY)), "hsaco");

    EXPECT_EQ(secureCache.put(recordSpec(), KEY, bytesOf("winner")), CacheWrite::STORED);
    EXPECT_EQ(lastStore->puts.load(), 1);

    const auto info = secureCache.info();
    EXPECT_FALSE(info.codeAllowed);
    EXPECT_TRUE(info.storeOpened);
    EXPECT_EQ(info.storeUrl, cfg.storeUrl);
    EXPECT_NE(info.placementSummary.find("alice:***@host/bucket"), std::string::npos);
    EXPECT_EQ(info.placementSummary.find("s3cr3t"), std::string::npos);
}

TEST(TestUnifiedCache, PruneNeverSelfEvictsNewlyWrittenEntryWithinConfiguredCap)
{
    {
        Harness harness;
        harness.config.maxEntries = 1;
        auto cache = harness.makeCache();
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("k1"), bytesOf("first")), CacheWrite::STORED);
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("k2"), bytesOf("second")), CacheWrite::STORED);
        StoreUsage usage;
        ASSERT_EQ(harness.l1->usage(usage), StoreStatus::OK);
        EXPECT_EQ(usage.rotatingEntries, 1U);
        auto peer = harness.makeCache();
        ASSERT_TRUE(peer->get(codeSpec(), bytesOf("k2")).has_value());
    }
    {
        Harness harness;
        harness.config.maxBytes = 1000;
        auto cache = harness.makeCache();
        const std::string payload(880, 'z');
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("b1"), bytesOf("small")), CacheWrite::STORED);
        ASSERT_EQ(cache->put(codeSpec(), bytesOf("b2"), bytesOf(payload)), CacheWrite::STORED);
        auto peer = harness.makeCache();
        ASSERT_TRUE(peer->get(codeSpec(), bytesOf("b2")).has_value());
    }
}

TEST(TestUnifiedCache, VerifyModePreservesStaleL1AndIfAbsentSemantics)
{
    Harness harness;
    auto writer = harness.makeCache();
    ASSERT_EQ(writer->put(codeSpec(), bytesOf("k"), bytesOf("stale")), CacheWrite::STORED);

    harness.config.verify = true;
    auto verifier = harness.makeCache();
    for(int i = 0; i < 2; ++i)
    {
        const auto out
            = verifier->getOrCreate(codeSpec(), bytesOf("k"), [] { return bytesOf("fresh"); });
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(*out, bytesOf("fresh"));
    }
    EXPECT_EQ(verifier->counters("plugins/test/code").verifyMismatches, 2U);

    Harness memHarness;
    memHarness.config.persistenceDisabled = true;
    memHarness.config.verify = true;
    auto memCache = memHarness.makeCache();
    EXPECT_EQ(memCache->put(recordSpec(), bytesOf("rk"), bytesOf("winner"), 0, PutMode::IF_ABSENT),
              CacheWrite::MEMORY_ONLY);
    EXPECT_EQ(memCache->put(recordSpec(), bytesOf("rk"), bytesOf("loser"), 0, PutMode::IF_ABSENT),
              CacheWrite::KEPT_EXISTING);
    memHarness.config.verify = false;
    const auto kept = memCache->get(recordSpec(), bytesOf("rk"));
    ASSERT_TRUE(kept.has_value());
    EXPECT_EQ(*kept->bytes, bytesOf("winner"));
}

TEST(TestUnifiedCache, MergeResetsResolverStateAcrossRetriesAndReplaceableIfAbsentKeepsL0)
{
    class RetryingMergeStore final : public ICacheStore
    {
    public:
        explicit RetryingMergeStore(std::shared_ptr<MemoryCacheStore> inner)
            : _inner(std::move(inner))
        {
        }
        std::string describe() const override
        {
            return "retrying";
        }
        StoreCapabilities capabilities() const override
        {
            return _inner->capabilities();
        }
        StoreStatus get(const CacheAddress& a, std::vector<uint8_t>& o) override
        {
            return _inner->get(a, o);
        }
        StoreStatus put(const CacheAddress& a, ConstBytes f, PutMode m) override
        {
            if(m == PutMode::IF_ABSENT)
            {
                return StoreStatus::UNSUPPORTED;
            }
            return _inner->put(a, f, m);
        }
        StoreStatus merge(const CacheAddress& a, const MergeResolver& r) override
        {
            (void)r(bytesOf("aborted"));
            return _inner->merge(a, r);
        }
        StoreStatus remove(const CacheAddress& a) override
        {
            return _inner->remove(a);
        }
        void touch(const CacheAddress& a) override
        {
            _inner->touch(a);
        }
        StoreStatus enumerate(std::string_view ns, std::vector<Sha256Digest>& o) override
        {
            return _inner->enumerate(ns, o);
        }
        StoreStatus usage(StoreUsage& o) override
        {
            return _inner->usage(o);
        }
        StoreStatus prune(const PruneTarget& t, PruneResult& res) override
        {
            return _inner->prune(t, res);
        }
        StoreStatus clear() override
        {
            return _inner->clear();
        }

    private:
        std::shared_ptr<MemoryCacheStore> _inner;
    };

    const auto backing = std::make_shared<MemoryCacheStore>();
    UnifiedCache cache(
        [] {
            CacheConfig cfg;
            cfg.root = "/fake";
            return cfg;
        },
        [](const CacheConfig&) {
            Placement p;
            p.l1Root = "/fake";
            p.l1Kind = FilesystemKind::LOCAL;
            p.summary = "local";
            return p;
        },
        [backing](const Placement&) { return std::make_unique<RetryingMergeStore>(backing); },
        [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; });

    NamespaceSpec smallLimit = recordSpec();
    smallLimit.maxEntryBytes = 8;
    int attempt = 0;
    EXPECT_EQ(cache.merge(smallLimit,
                          bytesOf("mk"),
                          bytesOf("ok"),
                          [&attempt](const auto&, ConstBytes in) {
                              ++attempt;
                              return attempt == 1
                                         ? std::optional<std::vector<uint8_t>>(
                                               std::vector<uint8_t>(32, 'x'))
                                         : std::optional<std::vector<uint8_t>>(
                                               std::vector<uint8_t>(in.data, in.data + in.size));
                          }),
              CacheWrite::STORED);
    EXPECT_EQ(cache.counters(smallLimit.name).oversize, 0U);

    // Replaceable IF_ABSENT on a store returning UNSUPPORTED still caches in L0.
    EXPECT_EQ(cache.put(recordSpec(), bytesOf("ifabs"), bytesOf("memo"), 0, PutMode::IF_ABSENT),
              CacheWrite::MEMORY_ONLY);
    const auto memo = cache.get(recordSpec(), bytesOf("ifabs"));
    ASSERT_TRUE(memo.has_value());
    EXPECT_EQ(*memo->bytes, bytesOf("memo"));
}

} // namespace
} // namespace hipdnn_backend::cache
