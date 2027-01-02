// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn_plugin_sdk/PluginCache.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_plugin_sdk/PluginLastErrorManager.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace plugin_cache = hipdnn_plugin_sdk::plugin_cache;

namespace
{

/// A backend cache with one value, recording every call made through its callbacks.
struct FakeCache
{
    hipdnnPluginCacheStatus_t getStatus = HIPDNN_PLUGIN_CACHE_MISS;
    hipdnnPluginCacheStatus_t putStatus = HIPDNN_PLUGIN_CACHE_HIT;
    std::vector<uint8_t> stored;
    int releaseContextTag = 0;
    int processScopeTag = 0;

    int getCalls = 0;
    void* getScope = nullptr;
    std::string getSuffix;
    uint32_t getSchema = 0;
    std::vector<uint8_t> getKey;

    int releaseCount = 0;
    void* lastReleaseContext = nullptr;

    int putCalls = 0;
    void* putScope = nullptr;
    std::string putSuffix;
    uint32_t putSchema = 0;
    std::vector<uint8_t> putKey;
    std::vector<uint8_t> putValue;
    uint32_t putFlags = 0;
};

std::vector<uint8_t> copyBytes(const void* data, size_t size)
{
    const auto* bytes = static_cast<const uint8_t*>(data);
    return size == 0 ? std::vector<uint8_t>{} : std::vector<uint8_t>(bytes, bytes + size);
}

std::vector<uint8_t> copyBytes(plugin_cache::ConstBytes bytes)
{
    return copyBytes(bytes.data, bytes.size);
}

hipdnnPluginCacheStatus_t fakeGet(void* userData,
                                  void* scope,
                                  const char* suffix,
                                  uint32_t schema,
                                  const void* key,
                                  size_t keySize,
                                  hipdnnPluginCacheValue_t* out)
{
    auto* fake = static_cast<FakeCache*>(userData);
    ++fake->getCalls;
    fake->getScope = scope;
    fake->getSuffix = suffix;
    fake->getSchema = schema;
    fake->getKey = copyBytes(key, keySize);
    if(fake->getStatus == HIPDNN_PLUGIN_CACHE_HIT
       || fake->getStatus == HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE)
    {
        out->data = fake->stored.data();
        out->size = fake->stored.size();
        out->release_context = &fake->releaseContextTag;
    }
    return fake->getStatus;
}

void fakeRelease(void* userData, void* releaseContext)
{
    auto* fake = static_cast<FakeCache*>(userData);
    ++fake->releaseCount;
    fake->lastReleaseContext = releaseContext;
}

hipdnnPluginCacheStatus_t fakePut(void* userData,
                                  void* scope,
                                  const char* suffix,
                                  uint32_t schema,
                                  const void* key,
                                  size_t keySize,
                                  const void* value,
                                  size_t valueSize,
                                  uint32_t flags)
{
    auto* fake = static_cast<FakeCache*>(userData);
    ++fake->putCalls;
    fake->putScope = scope;
    fake->putSuffix = suffix;
    fake->putSchema = schema;
    fake->putKey = copyBytes(key, keySize);
    fake->putValue = copyBytes(value, valueSize);
    fake->putFlags = flags;
    return fake->putStatus;
}

hipdnnPluginCacheCallbacks_t tableFor(FakeCache& fake)
{
    hipdnnPluginCacheCallbacks_t table{};
    table.struct_size = sizeof(hipdnnPluginCacheCallbacks_t);
    table.version = HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION;
    table.user_data = &fake;
    table.process_scope = &fake.processScopeTag;
    table.get = &fakeGet;
    table.release = &fakeRelease;
    table.put = &fakePut;
    return table;
}

// Only the reader invokes callbacks. The writer publishes immutable tables and never touches
// the probes. Distinct callback functions, user data and scopes must travel together.
struct CallbackProbe
{
    explicit CallbackProbe(int value)
        : tag(value)
    {
    }

    int tag;
    bool mismatch = false;
    int releases = 0;
    std::function<void()> onCall;

    void check(int expected, void* scope)
    {
        if(tag != expected || scope != &tag)
        {
            mismatch = true;
        }
        if(onCall)
        {
            onCall();
        }
    }
};

template <int Tag>
hipdnnPluginCacheCallbacks_t probeTable(CallbackProbe& probe)
{
    hipdnnPluginCacheCallbacks_t table{};
    table.struct_size = sizeof(table);
    table.version = HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION;
    table.user_data = &probe;
    table.process_scope = &probe.tag;
    table.get = [](void* userData,
                   void* scope,
                   const char*,
                   uint32_t,
                   const void*,
                   size_t,
                   hipdnnPluginCacheValue_t* out) {
        static_cast<CallbackProbe*>(userData)->check(Tag, scope);
        out->release_context = scope;
        return HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE;
    };
    table.release = [](void* userData, void* context) {
        auto& owner = *static_cast<CallbackProbe*>(userData);
        owner.check(Tag, context);
        ++owner.releases;
    };
    table.put = [](void* userData,
                   void* scope,
                   const char*,
                   uint32_t,
                   const void*,
                   size_t,
                   const void*,
                   size_t,
                   uint32_t) {
        static_cast<CallbackProbe*>(userData)->check(Tag, scope);
        return HIPDNN_PLUGIN_CACHE_HIT;
    };
    return table;
}

const std::vector<uint8_t> K_KEY{0x10, 0x00, 0x20, 0xff};

class TestPluginCache : public ::testing::Test
{
protected:
    void SetUp() override
    {
        plugin_cache::detail::clearCacheCallbacksForTesting();
        _fake.stored = {1, 2, 3, 4, 5};
    }

    void TearDown() override
    {
        plugin_cache::detail::clearCacheCallbacksForTesting();
    }

    void install()
    {
        const auto table = tableFor(_fake);
        ASSERT_EQ(plugin_cache::detail::setCacheCallbacks(&table), HIPDNN_PLUGIN_STATUS_SUCCESS);
        ASSERT_TRUE(plugin_cache::available());
    }

    /// Expects @p table to be refused with BAD_PARAM and to leave no table installed.
    static void expectRejected(const hipdnnPluginCacheCallbacks_t& table)
    {
        EXPECT_EQ(plugin_cache::detail::setCacheCallbacks(&table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        EXPECT_FALSE(plugin_cache::available());
        EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    }

    FakeCache _fake;
};

} // namespace

TEST_F(TestPluginCache, NothingInstalledMissesAndDrops)
{
    EXPECT_FALSE(plugin_cache::available());
    EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    EXPECT_FALSE(plugin_cache::put("code", 1, K_KEY, _fake.stored));
}

TEST_F(TestPluginCache, HitGivesTheBackendBytesAndReleasesOnce)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    {
        const auto entry = plugin_cache::get("code", 3, K_KEY);
        ASSERT_TRUE(entry.has_value());
        EXPECT_FALSE(entry->negative());
        EXPECT_EQ(entry->bytes().data, _fake.stored.data());
        EXPECT_EQ(copyBytes(entry->bytes()), _fake.stored);
        EXPECT_EQ(_fake.releaseCount, 0);
    }
    EXPECT_EQ(_fake.releaseCount, 1);
    EXPECT_EQ(_fake.lastReleaseContext, &_fake.releaseContextTag);
}

TEST_F(TestPluginCache, GetForwardsSuffixSchemaKeyAndProcessScope)
{
    install();
    EXPECT_FALSE(plugin_cache::get("winners/v1", 42, K_KEY).has_value());
    EXPECT_EQ(_fake.getCalls, 1);
    EXPECT_EQ(_fake.getScope, &_fake.processScopeTag);
    EXPECT_EQ(_fake.getSuffix, "winners/v1");
    EXPECT_EQ(_fake.getSchema, 42U);
    EXPECT_EQ(_fake.getKey, K_KEY);
}

TEST_F(TestPluginCache, MovedEntryReleasesOnce)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    {
        auto entry = plugin_cache::get("code", 1, K_KEY);
        ASSERT_TRUE(entry.has_value());
        const plugin_cache::CachedEntry moved(std::move(*entry));
        // The moved-from entry is checked on purpose: it must no longer own the bytes.
        // NOLINTNEXTLINE(bugprone-use-after-move)
        EXPECT_EQ(entry->bytes().size, 0U);
        EXPECT_EQ(copyBytes(moved.bytes()), _fake.stored);
        entry.reset();
        EXPECT_EQ(_fake.releaseCount, 0);
    }
    EXPECT_EQ(_fake.releaseCount, 1);
}

TEST_F(TestPluginCache, MoveAssignReleasesTheOverwrittenEntryOnce)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    {
        auto first = plugin_cache::get("code", 1, K_KEY);
        auto second = plugin_cache::get("code", 1, K_KEY);
        ASSERT_TRUE(first.has_value());
        ASSERT_TRUE(second.has_value());
        *first = std::move(*second);
        EXPECT_EQ(_fake.releaseCount, 1);
    }
    EXPECT_EQ(_fake.releaseCount, 2);
}

TEST_F(TestPluginCache, HitNegativeIsNegativeAndReleasesOnce)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE;
    {
        const auto entry = plugin_cache::get("records", 1, K_KEY);
        ASSERT_TRUE(entry.has_value());
        EXPECT_TRUE(entry->negative());
    }
    EXPECT_EQ(_fake.releaseCount, 1);
}

TEST_F(TestPluginCache, MissAndErrorReturnNothingAndReleaseNothing)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_MISS;
    EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_ERROR;
    EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    EXPECT_EQ(_fake.getCalls, 2);
    EXPECT_EQ(_fake.releaseCount, 0);
}

TEST_F(TestPluginCache, EntryReleasesThroughItsTableAfterAClear)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    {
        const auto entry = plugin_cache::get("code", 1, K_KEY);
        ASSERT_TRUE(entry.has_value());
        plugin_cache::detail::clearCacheCallbacksForTesting();
        EXPECT_FALSE(plugin_cache::available());
    }
    EXPECT_EQ(_fake.releaseCount, 1);
}

TEST_F(TestPluginCache, PutForwardsEveryArgumentExactly)
{
    install();
    const std::vector<uint8_t> value{9, 8, 7};
    EXPECT_TRUE(
        plugin_cache::put("winners/v1",
                          7,
                          K_KEY,
                          value,
                          HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE | HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT));
    EXPECT_EQ(_fake.putCalls, 1);
    EXPECT_EQ(_fake.putScope, &_fake.processScopeTag);
    EXPECT_EQ(_fake.putSuffix, "winners/v1");
    EXPECT_EQ(_fake.putSchema, 7U);
    EXPECT_EQ(_fake.putKey, K_KEY);
    EXPECT_EQ(_fake.putValue, value);
    EXPECT_EQ(_fake.putFlags,
              HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE | HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT);
}

TEST_F(TestPluginCache, PutDefaultsToNoFlags)
{
    install();
    _fake.putFlags = 0xffU;
    EXPECT_TRUE(plugin_cache::put("code", 1, K_KEY, _fake.stored));
    EXPECT_EQ(_fake.putFlags, 0U);
}

TEST_F(TestPluginCache, PutIsFalseWhenTheBackendDoesNotStore)
{
    install();
    _fake.putStatus = HIPDNN_PLUGIN_CACHE_MISS;
    EXPECT_FALSE(plugin_cache::put("code", 1, K_KEY, _fake.stored));
    _fake.putStatus = HIPDNN_PLUGIN_CACHE_ERROR;
    EXPECT_FALSE(plugin_cache::put("code", 1, K_KEY, _fake.stored));
    EXPECT_EQ(_fake.putCalls, 2);
}

TEST_F(TestPluginCache, SuffixWithANulNeverReachesTheBackend)
{
    install();
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    const std::string suffix("code\0x", 6);
    EXPECT_FALSE(plugin_cache::get(suffix, 1, K_KEY).has_value());
    EXPECT_FALSE(plugin_cache::put(suffix, 1, K_KEY, _fake.stored));
    EXPECT_EQ(_fake.getCalls, 0);
    EXPECT_EQ(_fake.putCalls, 0);
}

TEST_F(TestPluginCache, NullTableIsRejected)
{
    EXPECT_EQ(plugin_cache::detail::setCacheCallbacks(nullptr), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_FALSE(plugin_cache::available());
}

TEST_F(TestPluginCache, TableSmallerThanVersionOneIsRejected)
{
    auto table = tableFor(_fake);
    table.struct_size = plugin_cache::detail::K_CACHE_CALLBACKS_V1_SIZE - 1;
    expectRejected(table);
    EXPECT_NE(
        std::string(hipdnn_plugin_sdk::PluginLastErrorManager::getLastError()).find("struct_size"),
        std::string::npos);
}

TEST_F(TestPluginCache, VersionZeroIsRejected)
{
    auto table = tableFor(_fake);
    table.version = 0;
    expectRejected(table);
}

TEST_F(TestPluginCache, NullGetIsRejected)
{
    auto table = tableFor(_fake);
    table.get = nullptr;
    expectRejected(table);
}

TEST_F(TestPluginCache, NullReleaseIsRejected)
{
    auto table = tableFor(_fake);
    table.release = nullptr;
    expectRejected(table);
}

TEST_F(TestPluginCache, NullPutIsRejected)
{
    auto table = tableFor(_fake);
    table.put = nullptr;
    expectRejected(table);
}

TEST_F(TestPluginCache, RejectedTableKeepsTheInstalledOne)
{
    install();
    FakeCache other;
    auto table = tableFor(other);
    table.version = 0;
    EXPECT_EQ(plugin_cache::detail::setCacheCallbacks(&table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    EXPECT_EQ(_fake.getCalls, 1);
    EXPECT_EQ(other.getCalls, 0);
}

TEST_F(TestPluginCache, NewerLargerTableIsAccepted)
{
    auto table = tableFor(_fake);
    table.struct_size = sizeof(hipdnnPluginCacheCallbacks_t) + 16;
    table.version = 2;
    EXPECT_EQ(plugin_cache::detail::setCacheCallbacks(&table), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(plugin_cache::available());
}

TEST_F(TestPluginCache, InstalledTableIsACopy)
{
    auto table = tableFor(_fake);
    ASSERT_EQ(plugin_cache::detail::setCacheCallbacks(&table), HIPDNN_PLUGIN_STATUS_SUCCESS);
    FakeCache other;
    table = tableFor(other);
    EXPECT_FALSE(plugin_cache::get("code", 1, K_KEY).has_value());
    EXPECT_EQ(_fake.getCalls, 1);
    EXPECT_EQ(other.getCalls, 0);
}

TEST_F(TestPluginCache, ConcurrentInstallsKeepGetPutAndReleaseCoherent)
{
    CallbackProbe first{1};
    CallbackProbe second{2};
    const auto a = probeTable<1>(first);
    const auto b = probeTable<2>(second);
    auto& store = plugin_cache::detail::cacheCallbacksStore();
    store.install(a);

    constexpr int ITERATIONS = 10000;
    std::atomic<bool> start{false};
    std::thread writer([&]() {
        while(!start.load())
        {
            std::this_thread::yield();
        }
        for(int i = 0; i < ITERATIONS; ++i)
        {
            // A period of three changes the contents on reuse of the old eight-slot ring.
            store.install(i % 3 == 0 ? a : b);
        }
    });

    start.store(true);
    int hits = 0;
    int writes = 0;
    for(int i = 0; i < ITERATIONS; ++i)
    {
        const auto entry = plugin_cache::get("code", 1, K_KEY);
        if(entry && entry->negative())
        {
            ++hits;
        }
        if(plugin_cache::put("code", 1, K_KEY, K_KEY))
        {
            ++writes;
        }
    }
    writer.join();
    EXPECT_EQ(hits, ITERATIONS);
    EXPECT_EQ(writes, ITERATIONS);
    EXPECT_EQ(first.releases + second.releases, hits);
    EXPECT_FALSE(first.mismatch);
    EXPECT_FALSE(second.mismatch);
}

TEST_F(TestPluginCache, ClearCanCompleteInsideGetPutAndRelease)
{
    // Keep the future outside the callback so a lock regression fails by timeout, not deadlock.
    std::future<void> cleared;
    CallbackProbe probe{1};
    probe.onCall = [&]() {
        cleared
            = std::async(std::launch::async, plugin_cache::detail::clearCacheCallbacksForTesting);
        EXPECT_EQ(cleared.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    };
    const auto table = probeTable<1>(probe);
    auto& store = plugin_cache::detail::cacheCallbacksStore();
    store.install(table);
    auto entry = plugin_cache::get("code", 1, K_KEY);
    ASSERT_TRUE(entry.has_value());
    cleared.get();
    EXPECT_FALSE(plugin_cache::available());

    store.install(table);
    EXPECT_TRUE(plugin_cache::put("code", 1, K_KEY, K_KEY));
    cleared.get();
    EXPECT_FALSE(plugin_cache::available());

    store.install(table);
    entry.reset();
    cleared.get();
    EXPECT_FALSE(plugin_cache::available());
    EXPECT_EQ(probe.releases, 1);
    EXPECT_FALSE(probe.mismatch);
}

TEST_F(TestPluginCache, EntrySurvivesRepeatedTableReplacementsAndTrivialStoreTeardown)
{
    static_assert(std::is_trivially_destructible_v<plugin_cache::detail::CacheCallbacksStore>);
    install();
    const auto original = plugin_cache::detail::cacheCallbacksStore().snapshot();
    ASSERT_TRUE(original.has_value());
    _fake.getStatus = HIPDNN_PLUGIN_CACHE_HIT;
    auto entry = plugin_cache::get("code", 1, K_KEY);
    ASSERT_TRUE(entry.has_value());

    FakeCache replacement;
    for(int i = 0; i < 16; ++i)
    {
        const auto next = tableFor(replacement);
        ASSERT_EQ(plugin_cache::detail::setCacheCallbacks(&next), HIPDNN_PLUGIN_STATUS_SUCCESS);
    }
    plugin_cache::detail::clearCacheCallbacksForTesting();
    EXPECT_EQ(original->user_data, &_fake);
    EXPECT_EQ(original->process_scope, &_fake.processScopeTag);
    entry.reset();
    EXPECT_EQ(_fake.releaseCount, 1);
    EXPECT_EQ(replacement.releaseCount, 0);
}
