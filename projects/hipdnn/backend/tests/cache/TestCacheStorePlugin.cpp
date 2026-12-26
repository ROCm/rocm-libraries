// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "../TestPluginConstants.hpp"
#include "PlatformUtils.hpp"
#include "cache/CacheConfig.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/UnifiedCache.hpp"
#include "logging/Logging.hpp"
#include "plugin/SharedLibrary.hpp"
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/CachePluginApi.h>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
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

using hipdnn_test_sdk::utilities::IsolatedLogRecorder;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

std::filesystem::path fixturePluginDir()
{
    const auto root = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path();
    return root / hipdnn_backend::plugin_constants::getTestPluginDefaultDir()
           / "cache_store_fixture";
}

std::filesystem::path fixturePluginFile()
{
    for(const auto& entry : std::filesystem::directory_iterator(fixturePluginDir()))
    {
        if(entry.is_regular_file()
           && entry.path().extension() == hipdnn_data_sdk::utilities::SHARED_LIB_EXT)
        {
            return entry.path();
        }
    }
    return {};
}

struct ScopedPluginLogCapture
{
    IsolatedLogRecorder recorder = IsolatedLogRecorder::withCurrentLevel();
    hipdnnSeverity_t originalLevel = HIPDNN_SEV_OFF;

    ScopedPluginLogCapture()
    {
        EXPECT_EQ(logging::getGlobalLogLevel(originalLevel), HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(
            logging::setUserLogCallback(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                        HIPDNN_SEV_INFO,
                                        HIPDNN_LOG_CALLBACK_SYNC,
                                        this),
            HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(logging::setGlobalLogLevel(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    }

    ~ScopedPluginLogCapture()
    {
        (void)logging::setUserLogCallback(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                          HIPDNN_SEV_OFF,
                                          HIPDNN_LOG_CALLBACK_SYNC,
                                          this);
        (void)logging::setGlobalLogLevel(originalLevel);
    }
};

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

TEST(TestCacheStorePlugin, MissingUsageOrPrunePreservesReadsButDisablesAllWrites)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    const auto addr = makeAddr("plugins/test/code", 0x43);
    auto writer = manager.open("testmem-alias://managed", true);
    ASSERT_NE(writer, nullptr);
    ASSERT_EQ(writer->put(addr, bytesOf("original"), PutMode::REPLACE), StoreStatus::OK);

    for(const char* url : {"testmem-alias://managed?bad_table=null_usage",
                           "testmem-alias://managed?bad_table=null_prune",
                           "testro://managed"})
    {
        SCOPED_TRACE(url);
        auto store = manager.open(url, true);
        ASSERT_NE(store, nullptr);
        EXPECT_FALSE(store->capabilities().writable);
        EXPECT_EQ(store->put(addr, bytesOf("replacement"), PutMode::REPLACE),
                  StoreStatus::READ_ONLY);
        EXPECT_EQ(store->merge(addr, [](const auto&) { return bytesOf("merged"); }),
                  StoreStatus::READ_ONLY);
        EXPECT_EQ(store->remove(addr), StoreStatus::READ_ONLY);
        PruneResult result;
        EXPECT_EQ(store->prune({}, result), StoreStatus::READ_ONLY);
        EXPECT_EQ(store->clear(), StoreStatus::READ_ONLY);
        std::vector<uint8_t> out;
        ASSERT_EQ(store->get(addr, out), StoreStatus::OK);
        EXPECT_EQ(out, bytesOf("original"));
    }
}

TEST(TestCacheStorePlugin, MergeRetryRetainsEarlierResolverBuffersUntilReturn)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    auto store = manager.open("testmem-alias://merge-retries?retry_merge=1", true);
    ASSERT_NE(store, nullptr);
    const auto addr = makeAddr("plugins/test/code", 0x44);
    ASSERT_EQ(store->put(addr, bytesOf("initial"), PutMode::REPLACE), StoreStatus::OK);
    for(bool keep : {false, true})
    {
        int calls = 0;
        const auto resolve = [&](const auto& existing) -> std::optional<std::vector<uint8_t>> {
            EXPECT_EQ(existing, bytesOf(keep ? "committed" : "initial"));
            if(++calls == 1)
            {
                return bytesOf("first proposal");
            }
            if(keep)
            {
                return std::nullopt;
            }
            return bytesOf("committed");
        };
        ASSERT_EQ(store->merge(addr, resolve), StoreStatus::OK);
        EXPECT_EQ(calls, 2);
        std::vector<uint8_t> out;
        ASSERT_EQ(store->get(addr, out), StoreStatus::OK);
        EXPECT_EQ(out, bytesOf("committed"));
    }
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

TEST(TestCacheStorePlugin, FailedOpenLogsRedactedUrlAndStatusWithoutPluginError)
{
    CacheStorePluginManager manager({fixturePluginDir()});
    const ScopedPluginLogCapture capture;
    EXPECT_EQ(
        manager.open("testmem-alias://alice:s3cr3t@host/db?open_fail=1&token=private_tok", true),
        nullptr);
    const auto& recorder = capture.recorder;
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN,
                                          "could not open testmem-alias://alice:***@host/db"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR"));
    EXPECT_FALSE(recorder.hasLogContaining("fixture-private-detail"));
    EXPECT_FALSE(recorder.hasLogContaining("s3cr3t"));
    EXPECT_FALSE(recorder.hasLogContaining("private_tok"));
}

TEST(TestCacheStorePlugin, GlobalLogLevelUpdatesPropagateToLoadedCachePlugins)
{
    const ScopedEnvironmentVariableSetter pluginEnv("HIPDNN_CACHE_PLUGIN_DIR",
                                                    fixturePluginDir().u8string());
    // Trigger plugin load while log level is OFF.
    (void)CacheStorePluginManager::defaultInstance().getBackendInfos();

    // Raise global log level and verify HIPDNN_PLUGIN_LOG_INFO inside hipdnnCachePluginOpen fires.
    const ScopedPluginLogCapture capture;
    const auto& recorder = capture.recorder;

    const auto store
        = CacheStorePluginManager::defaultInstance().open("testmem://loglevel-check", true);
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "opening fixture cache store"))
        << recorder.getRecordedLogsAsString();

    StoreUsage usage{};
    ASSERT_EQ(store->usage(usage), StoreStatus::OK);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "querying fixture cache store usage"))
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

#if defined(__linux__)
TEST(TestCacheStorePlugin, VersionedLibrarySymlinksLoadOnceByCanonicalPath)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("cache_plugin_version");
    const auto& dir = scratch.path();
    const auto plugin = fixturePluginFile();
    ASSERT_FALSE(plugin.empty());
    const auto versioned = dir / "libstore.so.1.2";
    ASSERT_TRUE(std::filesystem::copy_file(plugin, versioned));
    std::filesystem::create_symlink(versioned.filename(), dir / "libstore.so.1");
    std::filesystem::create_symlink("libstore.so.1", dir / "libstore.so");
    std::filesystem::create_symlink("libstore.so", dir / "libalias.so");

    const ScopedPluginLogCapture capture;
    CacheStorePluginManager manager({dir, dir / "libstore.so"});
    ASSERT_NE(manager.open("testmem://versioned", true), nullptr);
    EXPECT_FALSE(capture.recorder.hasLogContaining("skipping duplicate scheme"));
    size_t count = 0;
    size_t maxLen = 0;
    manager.getLoadedPluginFiles(&count, nullptr, &maxLen);
    ASSERT_EQ(count, 1U);
    std::vector<char> path(maxLen);
    char* buffer = path.data();
    manager.getLoadedPluginFiles(&count, &buffer, &maxLen);
    EXPECT_EQ(std::filesystem::path(buffer), std::filesystem::canonical(versioned));
}
#endif

TEST(TestCacheStorePlugin, DirectoryDiscoverySkipsCyclicSymlinksAndLoadsValidPlugins)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("cache_plugin_loops");
    const auto& tempDir = scratch.path();

    std::error_code ec;
    std::filesystem::create_symlink("000_loop_b.txt", tempDir / "000_loop.txt", ec);
    if(ec)
    {
        GTEST_SKIP() << "Symbolic link creation unavailable: " << ec.message();
    }
    std::filesystem::create_symlink("000_loop.txt", tempDir / "000_loop_b.txt", ec);
    ASSERT_FALSE(ec) << ec.message();

    for(int i = 0; i < 32; ++i)
    {
        const auto name = std::string("loop_") + (i < 10 ? "0" : "") + std::to_string(i) + ".txt";
        std::filesystem::create_symlink(name, tempDir / name, ec);
        ASSERT_FALSE(ec) << ec.message();
    }
    std::filesystem::create_symlink("zzz_loop.txt", tempDir / "zzz_loop.txt", ec);
    ASSERT_FALSE(ec) << ec.message();

    const auto sharedLoopName
        = std::string("000_loop") + std::string(hipdnn_data_sdk::utilities::SHARED_LIB_EXT);
    std::filesystem::create_symlink(sharedLoopName, tempDir / sharedLoopName, ec);
    ASSERT_FALSE(ec) << ec.message();

    // Symlink fixture plugins into tempDir so Windows never LoadLibraryW-locks a copied DLL inside
    // tempDir while still exercising directory_iterator over tempDir.
    size_t linkedPlugins = 0;
    for(const auto& entry : std::filesystem::directory_iterator(fixturePluginDir()))
    {
        if(entry.is_regular_file()
           && entry.path().extension() == hipdnn_data_sdk::utilities::SHARED_LIB_EXT)
        {
            std::filesystem::create_symlink(entry.path(), tempDir / entry.path().filename(), ec);
            ASSERT_FALSE(ec) << ec.message();
            ++linkedPlugins;
        }
    }
    ASSERT_GT(linkedPlugins, 0U);

    CacheStorePluginManager manager({tempDir});
    EXPECT_TRUE(manager.hasSchemeForUrl("testmem://bucket/a"));
    EXPECT_TRUE(manager.hasSchemeForUrl("testunique://bucket/a"));
    EXPECT_NE(manager.open("testmem-alias://cyclic-ok", true), nullptr);
}

TEST(TestCacheStorePlugin, StructSizeValidationRejectsShortOutputsAndInvalidOpenOptions)
{
    CacheStorePluginManager manager({fixturePluginDir()});

    auto writer = manager.open("testmem-alias://struct-size-bucket", true);
    ASSERT_NE(writer, nullptr);
    const auto addr = makeAddr("plugins/test/code", 0x55);
    ASSERT_EQ(writer->put(addr, bytesOf("framed-entry"), PutMode::REPLACE), StoreStatus::OK);

    StoreUsage okUsage{};
    ASSERT_EQ(writer->usage(okUsage), StoreStatus::OK);
    EXPECT_EQ(okUsage.rotatingEntries, 1U);

    PruneTarget pruneTarget{};
    pruneTarget.maxBytes = 0;
    pruneTarget.maxEntries = 10;
    PruneResult pruneResult{};
    ASSERT_EQ(writer->prune(pruneTarget, pruneResult), StoreStatus::OK);
    EXPECT_TRUE(pruneResult.remainingKnown);

    // Undersized value struct_size returned by plugin fails get() cleanly.
    ASSERT_EQ(writer->put(addr, bytesOf("framed-entry"), PutMode::REPLACE), StoreStatus::OK);
    auto shortValStore = manager.open("testmem-alias://struct-size-bucket?bad_value=short", false);
    ASSERT_NE(shortValStore, nullptr);
    std::vector<uint8_t> out;
    EXPECT_EQ(shortValStore->get(addr, out), StoreStatus::FAILED);

    // Undersized usage struct_size returned by plugin fails usage() cleanly.
    auto shortUsageStore
        = manager.open("testmem-alias://struct-size-bucket?bad_usage=short", false);
    ASSERT_NE(shortUsageStore, nullptr);
    StoreUsage badUsage{};
    EXPECT_EQ(shortUsageStore->usage(badUsage), StoreStatus::FAILED);

    // Undersized prune result / remaining struct_size fails prune() cleanly.
    auto shortPruneResStore
        = manager.open("testmem-alias://struct-size-bucket?bad_prune_result=short", true);
    ASSERT_NE(shortPruneResStore, nullptr);
    EXPECT_EQ(shortPruneResStore->prune(pruneTarget, pruneResult), StoreStatus::FAILED);

    auto shortPruneRemStore
        = manager.open("testmem-alias://struct-size-bucket?bad_prune_remaining=short", true);
    ASSERT_NE(shortPruneRemStore, nullptr);
    EXPECT_EQ(shortPruneRemStore->prune(pruneTarget, pruneResult), StoreStatus::FAILED);

    // Direct C ABI checks on hipdnnCachePluginOpen options and struct_size validation.
    const auto pluginFile = fixturePluginFile();
    ASSERT_FALSE(pluginFile.empty());

    const plugin::SharedLibrary lib(pluginFile);
    auto* openFn = lib.getSymbol<decltype(&hipdnnCachePluginOpen)>("hipdnnCachePluginOpen");
    ASSERT_NE(openFn, nullptr);

    hipdnnCacheStoreTable_t table{};
    table.struct_size = sizeof(table);

    EXPECT_EQ(openFn(nullptr, &table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);

    hipdnnCachePluginOpenOptions_t shortOpts{};
    shortOpts.struct_size = HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE - 1;
    shortOpts.url = "testmem://direct";
    EXPECT_EQ(openFn(&shortOpts, &table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);

    hipdnnCachePluginOpenOptions_t reservedOpts{};
    reservedOpts.struct_size = sizeof(reservedOpts);
    reservedOpts.url = "testmem://direct";
    reservedOpts.reserved = 1U;
    EXPECT_EQ(openFn(&reservedOpts, &table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);

    hipdnnCachePluginOpenOptions_t unknownFlagOpts{};
    unknownFlagOpts.struct_size = sizeof(unknownFlagOpts);
    unknownFlagOpts.url = "testmem://direct";
    unknownFlagOpts.flags = HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE | (1U << 7);
    EXPECT_EQ(openFn(&unknownFlagOpts, &table), HIPDNN_PLUGIN_STATUS_BAD_PARAM);

    hipdnnCachePluginOpenOptions_t validOpts{};
    validOpts.struct_size = sizeof(validOpts);
    validOpts.url = "testmem://direct";
    validOpts.flags = HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE;
    ASSERT_EQ(openFn(&validOpts, &table), HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(table.prune, nullptr);

    hipdnnCacheStorePruneTarget_t cTarget{};
    cTarget.struct_size = sizeof(cTarget);
    hipdnnCacheStorePruneResult_t cResult{};
    cResult.struct_size = sizeof(cResult);
    EXPECT_EQ(table.prune(table.user_data, &cTarget, &cResult, nullptr), HIPDNN_CACHE_STORE_OK);
    EXPECT_EQ(cResult.remaining_known, 0U);
    if(table.destroy != nullptr)
    {
        table.destroy(table.user_data);
    }
}
} // namespace
} // namespace hipdnn_backend::cache
