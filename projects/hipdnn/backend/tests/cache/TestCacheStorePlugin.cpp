// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "../TestPluginConstants.hpp"
#include "PlatformUtils.hpp"
#include "cache/CacheConfig.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/UnifiedCache.hpp"

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

/// @file TestCacheStorePlugin.cpp
/// @brief RFC 0026 §8.3 (R17): cache-store plugin discovery, scheme registration, read-only
/// latching, description redaction fallback, C9 back-off, and process-exit short-circuiting.
namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

std::filesystem::path fixturePluginDir()
{
    const auto root = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path();
    return root / hipdnn_backend::plugin_constants::getTestPluginDefaultDir()
           / "cache_store_fixture";
}

CacheAddress makeAddr(std::string_view ns, uint8_t tag, bool pinned = false)
{
    CacheAddress addr;
    addr.nameSpace = ns;
    addr.digest.fill(tag);
    addr.pinned = pinned;
    return addr;
}

std::vector<uint8_t> bytesOf(std::string_view s)
{
    return {s.begin(), s.end()};
}

TEST(TestCacheStorePlugin, SchemesMatchCaseInsensitivelyAndDuplicateSchemeIsSkipped)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    EXPECT_TRUE(manager.hasSchemeForUrl("testmem://bucket/a"));
    EXPECT_TRUE(manager.hasSchemeForUrl("TESTMEM://bucket/a"));
    EXPECT_TRUE(manager.hasSchemeForUrl("testmem-alias://bucket/a"));
    EXPECT_TRUE(manager.hasSchemeForUrl("testunique://bucket/a"));
    EXPECT_FALSE(manager.hasSchemeForUrl("file:///tmp/cache"));
    EXPECT_FALSE(manager.hasSchemeForUrl("unknown://bucket/a"));

    // Both plugins claim `testmem`: the first alphabetically (`hipdnn_test_cache_store_plugin` vs
    // `hipdnn_test_cache_store_duplicate_plugin` — duplicate sorts first because 'd' < 'p'!) wins
    // `testmem`, while the other plugin still registers its non-colliding schemes.
    auto uniqueStore = manager.open("testunique://shared", true);
    ASSERT_NE(uniqueStore, nullptr);
    EXPECT_NE(uniqueStore->describe().find("duplicate fixture store"), std::string::npos);

    auto aliasStore = manager.open("TESTMEM-ALIAS://shared", true);
    ASSERT_NE(aliasStore, nullptr);
    EXPECT_NE(aliasStore->describe().find("testmem store"), std::string::npos);
}

TEST(TestCacheStorePlugin, ReadOnlyMinimalPluginNeedsOnlyGetAndRelease)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    auto writer = manager.open("testmem-alias://ro-bucket", true);
    ASSERT_NE(writer, nullptr);
    const auto addr = makeAddr("plugins/test/code", 0x42);
    ASSERT_EQ(writer->put(addr, bytesOf("framed-payload"), PutMode::REPLACE), StoreStatus::OK);

    auto reader = manager.open("testro://ro-bucket", false);
    ASSERT_NE(reader, nullptr);
    const auto caps = reader->capabilities();
    EXPECT_FALSE(caps.writable);
    EXPECT_TRUE(caps.sharedReadSafe);
    EXPECT_FALSE(caps.enumerable);
    EXPECT_FALSE(caps.atomicMerge);

    std::vector<uint8_t> out;
    ASSERT_EQ(reader->get(addr, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("framed-payload"));
    EXPECT_EQ(reader->put(addr, bytesOf("x"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    EXPECT_EQ(reader->remove(addr), StoreStatus::READ_ONLY);
}

TEST(TestCacheStorePlugin, ReadOnlyStatusLatchesWritableOffAndOmittedDescribeRedactsSecrets)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    auto store = manager.open(
        "testnodesc://alice:s3cr3t@host:5432/db?flip_readonly=1&token=my_tok&api_key=k9", true);
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(store->capabilities().writable);

    const auto desc = store->describe();
    EXPECT_EQ(desc.find("s3cr3t"), std::string::npos) << desc;
    EXPECT_EQ(desc.find("my_tok"), std::string::npos) << desc;
    EXPECT_EQ(desc.find("k9"), std::string::npos) << desc;
    EXPECT_NE(desc.find("alice:***@"), std::string::npos) << desc;

    const auto addr = makeAddr("plugins/test/code", 0x11);
    EXPECT_EQ(store->put(addr, bytesOf("v"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    // C6: once a writable plugin store reports READ_ONLY, writable latches off from then on.
    EXPECT_FALSE(store->capabilities().writable);
    EXPECT_EQ(store->remove(addr), StoreStatus::READ_ONLY);
}

TEST(TestCacheStorePlugin, ProcessExitShortCircuitsWithoutCallingIntoPlugin)
{
    bool exiting = false;
    CacheStorePluginManager manager({fixturePluginDir()}, [&exiting] { return exiting; });
    auto store = manager.open("testmem-alias://exit-bucket?crash_on_destroy=1", true);
    ASSERT_NE(store, nullptr);

    const auto addr = makeAddr("plugins/test/code", 0x77);
    ASSERT_EQ(store->put(addr, bytesOf("before-exit"), PutMode::REPLACE), StoreStatus::OK);

    exiting = true;
    std::vector<uint8_t> out;
    EXPECT_EQ(store->get(addr, out), StoreStatus::MISS);
    EXPECT_EQ(store->put(addr, bytesOf("after-exit"), PutMode::REPLACE), StoreStatus::FAILED);
    store.reset();
}

TEST(TestCacheStorePlugin, RepeatedTimeoutsTriggerC9Backoff)
{
    std::chrono::steady_clock::time_point now{};
    std::vector<std::string> warnings;
    CacheStorePluginManager manager({fixturePluginDir()}, {}, [&] {
        BackoffOptions opts;
        opts.failuresToBackOff = 3;
        opts.firstBackoff = std::chrono::milliseconds(1000);
        opts.now = [&now] { return now; };
        opts.log = [&warnings](const std::string& msg) { warnings.push_back(msg); };
        return opts;
    });

    auto store = manager.open("testmem-alias://down-bucket?timeout=1", true);
    ASSERT_NE(store, nullptr);
    const auto addr = makeAddr("plugins/test/code", 0x99);
    std::vector<uint8_t> out;
    for(int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(store->get(addr, out), StoreStatus::TIMEOUT);
    }
    EXPECT_EQ(warnings.size(), 1U);
}

TEST(TestCacheStorePlugin, StoreUrlRoutesUnifiedCacheL1ThroughConfiguredPlugin)
{
    const auto pluginDir = fixturePluginDir().u8string();
    const ScopedEnvironmentVariableSetter pluginEnv("HIPDNN_CACHE_PLUGIN_DIR", pluginDir);
    const ScopedEnvironmentVariableSetter urlEnv("HIPDNN_CACHE_STORE_URL",
                                                 "testmem-alias://unified-l1-bucket");

    NamespaceSpec spec;
    spec.name = "plugins/test/code";
    spec.code = true;
    const auto key = bytesOf("k1");

    UnifiedCache writer(
        resolveCacheConfig,
        [](const CacheConfig& cfg) {
            Placement p;
            p.storeUrl = cfg.storeUrl;
            p.l1Kind = FilesystemKind::SHARED;
            p.summary = "plugin L1";
            return p;
        },
        [](const Placement& p) {
            return CacheStorePluginManager::defaultInstance().open(p.storeUrl, true);
        },
        [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; },
        openSharedSource);
    EXPECT_EQ(writer.put(spec, key, bytesOf("compiled-hsaco")), CacheWrite::STORED);

    UnifiedCache reader(
        resolveCacheConfig,
        [](const CacheConfig& cfg) {
            Placement p;
            p.storeUrl = cfg.storeUrl;
            p.l1Kind = FilesystemKind::SHARED;
            p.summary = "plugin L1";
            return p;
        },
        [](const Placement& p) {
            return CacheStorePluginManager::defaultInstance().open(p.storeUrl, true);
        },
        [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; },
        openSharedSource);
    const auto hit = reader.get(spec, key);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(*hit->bytes, bytesOf("compiled-hsaco"));
}

} // namespace
} // namespace hipdnn_backend::cache
