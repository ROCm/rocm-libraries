// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "../TestPluginConstants.hpp"
#include "PlatformUtils.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/MemoryCacheStore.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

/// @file TestCacheStoreContract.cpp
/// @brief RFC 0026 §16.1: the store contract, run against every store implementation. A store
/// passes only if the core can rely on it without knowing which store it is.
namespace hipdnn_backend::cache
{
namespace
{

Sha256Digest digestOf(uint8_t seed)
{
    Sha256Digest digest{};
    for(size_t i = 0; i < digest.size(); ++i)
    {
        digest[i] = static_cast<uint8_t>(seed + i);
    }
    return digest;
}

CacheAddress addressOf(std::string_view nameSpace, uint8_t seed, bool pinned = false)
{
    CacheAddress address;
    address.nameSpace = nameSpace;
    address.digest = digestOf(seed);
    address.pinned = pinned;
    return address;
}

std::vector<uint8_t> bytesOf(const std::string& text)
{
    return {text.begin(), text.end()};
}

enum class StoreKind
{
    MEMORY,
    FILE,
    PLUGIN,
};

class TestCacheStoreContract : public ::testing::TestWithParam<StoreKind>
{
protected:
    void SetUp() override
    {
        std::random_device device;
        const auto unique = std::to_string(device()) + "_" + std::to_string(device());
        if(GetParam() == StoreKind::MEMORY)
        {
            _store = std::make_unique<MemoryCacheStore>();
            return;
        }
        if(GetParam() == StoreKind::PLUGIN)
        {
            const auto fixtureDir
                = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
                  / hipdnn_backend::plugin_constants::getTestPluginDefaultDir()
                  / "cache_store_fixture";
            CacheStorePluginManager manager({fixtureDir});
            _store = manager.open("testmem-alias://contract_" + unique, true);
            ASSERT_NE(_store, nullptr);
            return;
        }
        _root = std::filesystem::temp_directory_path() / ("hipdnn_store_contract_" + unique);
        std::filesystem::create_directories(_root);
        FileStoreOptions options;
        options.root = _root;
        _store = std::make_unique<FileCacheStore>(options);
    }

    void TearDown() override
    {
        _store.reset();
        if(!_root.empty())
        {
            std::error_code ignored;
            std::filesystem::remove_all(_root, ignored);
        }
    }

    std::filesystem::path _root;
    std::unique_ptr<ICacheStore> _store;
};

INSTANTIATE_TEST_SUITE_P(Stores,
                         TestCacheStoreContract,
                         ::testing::Values(StoreKind::MEMORY, StoreKind::FILE, StoreKind::PLUGIN),
                         [](const ::testing::TestParamInfo<StoreKind>& info) {
                             switch(info.param)
                             {
                             case StoreKind::MEMORY:
                                 return std::string("Memory");
                             case StoreKind::PLUGIN:
                                 return std::string("Plugin");
                             case StoreKind::FILE:
                             default:
                                 return std::string("File");
                             }
                         });

TEST_P(TestCacheStoreContract, GetReturnsTheWholeValueOfTheLastPut)
{
    auto& store = *_store;
    const auto address = addressOf("plugins/test/code", 1);
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::MISS);

    const auto first = bytesOf("first value");
    ASSERT_EQ(store.put(address, first, PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, first);

    const auto second = bytesOf("a different, longer second value");
    ASSERT_EQ(store.put(address, second, PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, second);
}

TEST_P(TestCacheStoreContract, IfAbsentKeepsTheExistingEntry)
{
    auto& store = *_store;
    const auto address = addressOf("plugins/test/code", 2);
    const auto first = bytesOf("kept");
    ASSERT_EQ(store.put(address, first, PutMode::IF_ABSENT), StoreStatus::OK);
    EXPECT_EQ(store.put(address, bytesOf("refused"), PutMode::IF_ABSENT), StoreStatus::EXISTS);

    std::vector<uint8_t> out;
    ASSERT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, first);
}

TEST_P(TestCacheStoreContract, AddressesAreSeparatedByNamespaceAndClass)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("plugins/a/code", 3), bytesOf("a"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("plugins/b/code", 3), bytesOf("b"), PutMode::REPLACE),
              StoreStatus::OK);

    std::vector<uint8_t> out;
    ASSERT_EQ(store.get(addressOf("plugins/a/code", 3), out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("a"));
    ASSERT_EQ(store.get(addressOf("plugins/b/code", 3), out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("b"));

    std::vector<Sha256Digest> listed;
    ASSERT_EQ(store.enumerate("plugins/a/code", listed), StoreStatus::OK);
    ASSERT_EQ(listed.size(), 1U);
    EXPECT_EQ(listed.front(), digestOf(3));
}

TEST_P(TestCacheStoreContract, RemoveDeletesOnlyThatEntry)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("selection", 4), bytesOf("x"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("selection", 5), bytesOf("y"), PutMode::REPLACE),
              StoreStatus::OK);
    EXPECT_EQ(store.remove(addressOf("selection", 4)), StoreStatus::OK);
    EXPECT_EQ(store.remove(addressOf("selection", 4)), StoreStatus::MISS);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(addressOf("selection", 4), out), StoreStatus::MISS);
    EXPECT_EQ(store.get(addressOf("selection", 5), out), StoreStatus::OK);
}

TEST_P(TestCacheStoreContract, UsageCountsEachClass)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("selection", 6, true), bytesOf("pinned"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("plugins/t/code", 7), bytesOf("rot"), PutMode::REPLACE),
              StoreStatus::OK);
    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.pinnedEntries, 1U);
    EXPECT_EQ(usage.pinnedBytes, 6U);
    EXPECT_EQ(usage.rotatingEntries, 1U);
    EXPECT_EQ(usage.rotatingBytes, 3U);
}

TEST_P(TestCacheStoreContract, PruneMeetsTheTargetAndKeepsPinnedWithinBudget)
{
    auto& store = *_store;
    for(uint8_t i = 0; i < 6; ++i)
    {
        ASSERT_EQ(store.put(addressOf("plugins/t/code", i), bytesOf("rotating"), PutMode::REPLACE),
                  StoreStatus::OK);
    }
    for(uint8_t i = 100; i < 102; ++i)
    {
        ASSERT_EQ(store.put(addressOf("selection", i, true), bytesOf("pinned"), PutMode::REPLACE),
                  StoreStatus::OK);
    }

    PruneTarget target;
    target.maxBytes = 1000;
    target.maxEntries = 4;
    target.pinnedMaxBytes = 1000;
    target.pinnedMaxEntries = 2;
    PruneResult result;
    ASSERT_EQ(store.prune(target, result), StoreStatus::OK);

    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_LE(usage.pinnedEntries + usage.rotatingEntries, 4U);
    // Rotating entries go first, so both pinned entries survive.
    EXPECT_EQ(usage.pinnedEntries, 2U);
    EXPECT_EQ(result.removedEntries, 4U);
}

TEST_P(TestCacheStoreContract, PrunedPinnedEntriesWithinBudgetStayAndRemainingIsReported)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("selection", 20, true), bytesOf("p1"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("selection", 21, true), bytesOf("p2"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("plugins/t/code", 22), bytesOf("r"), PutMode::REPLACE),
              StoreStatus::OK);

    // The total target allows one entry, but both pinned entries are within their budget.
    PruneTarget target;
    target.maxBytes = 1000;
    target.maxEntries = 1;
    target.pinnedMaxBytes = 1000;
    target.pinnedMaxEntries = 2;
    PruneResult result;
    ASSERT_EQ(store.prune(target, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1U);

    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.pinnedEntries, 2U);
    EXPECT_EQ(usage.rotatingEntries, 0U);
    ASSERT_TRUE(result.remainingKnown);
    EXPECT_EQ(result.remaining.pinnedEntries, usage.pinnedEntries);
    EXPECT_EQ(result.remaining.pinnedBytes, usage.pinnedBytes);
    EXPECT_EQ(result.remaining.rotatingEntries, usage.rotatingEntries);
}

TEST_P(TestCacheStoreContract, OverBudgetPinnedEntriesAreEvictedEvenWhenTotalFitsTarget)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("selection", 30, true), bytesOf("p1"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("selection", 31, true), bytesOf("p2"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("selection", 32, true), bytesOf("p3"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("plugins/t/code", 33), bytesOf("r1"), PutMode::REPLACE),
              StoreStatus::OK);

    PruneTarget target;
    target.maxBytes = 10000;
    target.maxEntries = 1000;
    target.pinnedMaxBytes = 10000;
    target.pinnedMaxEntries = 1;
    PruneResult result;
    ASSERT_EQ(store.prune(target, result), StoreStatus::OK);

    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.pinnedEntries, 1U);
    EXPECT_EQ(usage.rotatingEntries, 1U);
    EXPECT_EQ(result.removedEntries, 2U);
}

TEST_P(TestCacheStoreContract, ClearRemovesEverything)
{
    auto& store = *_store;
    ASSERT_EQ(store.put(addressOf("selection", 8, true), bytesOf("x"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(addressOf("plugins/t/code", 9), bytesOf("y"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.clear(), StoreStatus::OK);
    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.pinnedEntries + usage.rotatingEntries, 0U);
}

TEST_P(TestCacheStoreContract, MergeIsOneStepUnderConcurrency)
{
    auto& store = *_store;
    if(!store.capabilities().atomicMerge)
    {
        GTEST_SKIP() << "store has no atomic merge";
    }
    // Each merge appends one byte to the existing value. Lost updates would leave fewer bytes.
    const auto address = addressOf("selection", 10, true);
    constexpr int THREADS = 4;
    constexpr int MERGES = 5;
    constexpr auto RETRY_BUDGET = std::chrono::seconds(30);
    std::atomic<int> ready{0};
    std::atomic<int> failures{0};
    const auto startDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    const auto deadline = std::chrono::steady_clock::now() + RETRY_BUDGET;
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(int t = 0; t < THREADS; ++t)
    {
        threads.emplace_back([&] {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while(ready.load(std::memory_order_acquire) < THREADS
                  && std::chrono::steady_clock::now() < startDeadline)
            {
                std::this_thread::yield();
            }
            for(int i = 0; i < MERGES; ++i)
            {
                // A store may time out under contention (C5); retry within a bounded wall-clock
                // budget so a store that always times out fails here instead of hanging the suite.
                StoreStatus status = StoreStatus::TIMEOUT;
                do
                {
                    status = store.merge(address, [](const auto& existing) {
                        auto next = existing.value_or(std::vector<uint8_t>{});
                        next.push_back(1);
                        return std::optional<std::vector<uint8_t>>(next);
                    });
                    if(status == StoreStatus::TIMEOUT)
                    {
                        std::this_thread::yield();
                    }
                } while(status == StoreStatus::TIMEOUT
                        && std::chrono::steady_clock::now() < deadline);
                if(status != StoreStatus::OK)
                {
                    ++failures;
                    break;
                }
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
    EXPECT_EQ(failures.load(), 0);
    std::vector<uint8_t> out;
    ASSERT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out.size(), static_cast<size_t>(THREADS * MERGES));
}

TEST_P(TestCacheStoreContract, MergeCanKeepTheExistingEntry)
{
    auto& store = *_store;
    if(!store.capabilities().atomicMerge)
    {
        GTEST_SKIP() << "store has no atomic merge";
    }
    const auto address = addressOf("selection", 11, true);
    ASSERT_EQ(store.put(address, bytesOf("existing"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.merge(address,
                          [](const auto& existing) {
                              EXPECT_TRUE(existing.has_value());
                              return std::optional<std::vector<uint8_t>>{};
                          }),
              StoreStatus::OK);
    std::vector<uint8_t> out;
    ASSERT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("existing"));
}

} // namespace
} // namespace hipdnn_backend::cache
