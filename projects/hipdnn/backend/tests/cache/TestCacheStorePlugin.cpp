// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "../TestPluginConstants.hpp"
#include "PlatformUtils.hpp"
#include "cache/CacheConfig.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/UnifiedCache.hpp"
#include "logging/Logging.hpp"
#include <hipdnn_plugin_sdk/CachePluginApi.h>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

/// @file TestCacheStorePlugin.cpp
/// @brief RFC 0026 §8.3 (R17): cache-store plugin discovery, scheme registration, read-only
/// latching, description redaction fallback, C9 back-off, local-only clamping, and process-exit
/// short-circuiting.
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

TEST(TestCacheStorePlugin, StoreUrlRoutesUnifiedCacheL1ThroughPluginAndClampsLocalOnlyToMemory)
{
    const auto pluginDir = fixturePluginDir().u8string();
    const ScopedEnvironmentVariableSetter pluginEnv("HIPDNN_CACHE_PLUGIN_DIR", pluginDir);
    const ScopedEnvironmentVariableSetter urlEnv("HIPDNN_CACHE_STORE_URL",
                                                 "testmem-alias://unified-l1-bucket");

    NamespaceSpec spec;
    spec.name = "plugins/test/code";
    spec.code = true;
    const auto key = bytesOf("k1");

    const auto makeNodeCache = [] {
        return std::make_unique<UnifiedCache>(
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
            [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; });
    };

    auto writer = makeNodeCache();
    EXPECT_EQ(writer->put(spec, key, bytesOf("compiled-hsaco")), CacheWrite::STORED);
    // Local-only namespaces (`identity/files`) stay in L0 under a networked store URL (§8.5).
    EXPECT_EQ(writer->put(fileDigestSpec(), bytesOf("local-inode"), bytesOf("digest")),
              CacheWrite::MEMORY_ONLY);

    auto reader = makeNodeCache();
    const auto hit = reader->get(spec, key);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(*hit->bytes, bytesOf("compiled-hsaco"));
    EXPECT_FALSE(reader->get(fileDigestSpec(), bytesOf("local-inode")).has_value());
}

TEST(TestCacheStorePlugin, RejectsReservedFileSchemeNonCachePluginsOpenFailuresAndBadTables)
{
    const auto engineFixtureDir = fixturePluginDir().parent_path() / "codegen_fixture_revisions";
    CacheStorePluginManager manager({fixturePluginDir(), engineFixtureDir});

    // Fixture lists "file" in hipdnnCachePluginGetSchemes, which must never shadow built-in "file".
    EXPECT_FALSE(manager.hasSchemeForUrl("file:///tmp/cache"));
    const auto infos = manager.getBackendInfos();
    ASSERT_FALSE(infos.empty());
    EXPECT_TRUE(infos.front().isBuiltIn);
    EXPECT_EQ(infos.front().schemes, "file");
    EXPECT_EQ(infos.front().apiVersion, HIPDNN_CACHE_API_VERSION);
    for(size_t i = 1; i < infos.size(); ++i)
    {
        EXPECT_EQ(infos[i].schemes.find("file"), std::string::npos) << infos[i].schemes;
        EXPECT_EQ(infos[i].apiVersion, HIPDNN_CACHE_API_VERSION);
    }

    EXPECT_EQ(manager.open("testmem://fail-bucket?open_fail=1", true), nullptr);
    EXPECT_EQ(manager.open("testmem://bad-v0?bad_table=version0", true), nullptr);
    EXPECT_EQ(manager.open("testmem://bad-short?bad_table=short", true), nullptr);
    EXPECT_EQ(manager.open("testmem://bad-get?bad_table=null_get", true), nullptr);
    EXPECT_EQ(manager.open("testmem://bad-rel?bad_table=null_release", true), nullptr);
}

TEST(TestCacheStorePlugin, GlobalLogLevelUpdatesPropagateToLoadedCachePlugins)
{
    const ScopedEnvironmentVariableSetter pluginEnv("HIPDNN_CACHE_PLUGIN_DIR",
                                                    fixturePluginDir().u8string());
    // Trigger plugin load while log level is OFF.
    (void)CacheStorePluginManager::defaultInstance().getBackendInfos();

    // Raise global log level and verify HIPDNN_PLUGIN_LOG_INFO inside hipdnnCachePluginOpen fires.
    int callbackToken = 0;
    hipdnnSeverity_t originalLevel = HIPDNN_SEV_OFF;
    ASSERT_EQ(logging::getGlobalLogLevel(originalLevel), HIPDNN_STATUS_SUCCESS);
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto cb
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::getIsolatedUserRecordingCallback();
    ASSERT_EQ(
        logging::setUserLogCallback(cb, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &callbackToken),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(logging::setGlobalLogLevel(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    const struct RestoreLogGuard
    {
        hipdnnUserLogCallback_t callback;
        void* token;
        hipdnnSeverity_t saved;
        ~RestoreLogGuard()
        {
            (void)logging::setUserLogCallback(
                callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, token);
            (void)logging::setGlobalLogLevel(saved);
        }
    } restore{cb, &callbackToken, originalLevel};

    const auto store
        = CacheStorePluginManager::defaultInstance().open("testmem://loglevel-check", true);
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "opening fixture cache store"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestCacheStorePlugin, ConcurrentDefaultInstanceAccessAndPathUpdatesAreRaceFree)
{
    const ScopedEnvironmentVariableSetter clearPluginDir("HIPDNN_CACHE_PLUGIN_DIR", "");
    std::vector<std::thread> workers;
    workers.reserve(4);
    for(int t = 0; t < 4; ++t)
    {
        workers.emplace_back([t] {
            for(int iter = 0; iter < 64; ++iter)
            {
                if(t % 2 == 0)
                {
                    const auto infos = CacheStorePluginManager::defaultInstance().getBackendInfos();
                    EXPECT_FALSE(infos.empty());
                }
                else
                {
                    CacheStorePluginManager::defaultInstance().setPluginPaths(
                        {}, HIPDNN_PLUGIN_LOADING_ADDITIVE, false);
                }
            }
        });
    }
    for(auto& w : workers)
    {
        w.join();
    }
}
} // namespace
} // namespace hipdnn_backend::cache
