// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "PlatformUtils.hpp"
#include "ScopedBackendWarningCapture.hpp"
#include "TestPluginConstants.hpp"
#include "cache/CodeIdentity.hpp"
#include "cache/UnifiedCache.hpp"
#include "plugin/EnginePlugin.hpp"
#include "plugin/EnginePluginManager.hpp"
#include "plugin/EngineRevisions.hpp"
#include "plugin/SharedLibrary.hpp"
#include "plugins/codegen_fixture/CodegenFixturePlugin.hpp"
#include "plugins/mocks/MockEnginePlugin.hpp"
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

/// @file TestEngineRevisions.cpp
/// @brief Engine revisions (RFC 0026 §7.1, §7.4): the generated
/// hipdnnEnginePluginGetEngineRevisions entry point, EnginePlugin's reading of it, and the
/// per-engine revisions EnginePluginManager resolves lazily on first lookup or falls back to.

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;
using hipdnn_backend::test_utilities::ScopedBackendWarningCapture;

namespace
{

// NOLINTBEGIN(bugprone-throwing-static-initialization) test constants
const auto TEST_PLUGIN_ROOT
    = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
      / plugin_constants::getTestPluginDefaultDir();

const auto CODEGEN_FIXTURE_DIR = TEST_PLUGIN_ROOT / "codegen_fixture";
const auto CODEGEN_FIXTURE_PATH
    = CODEGEN_FIXTURE_DIR / hipdnn_data_sdk::utilities::getLibraryName(TEST_ENGINE_PLUGIN1_NAME);

const auto REVISIONS_FIXTURE_DIR = TEST_PLUGIN_ROOT / "codegen_fixture_revisions";
const auto REVISIONS_FIXTURE_PATH
    = REVISIONS_FIXTURE_DIR
      / hipdnn_data_sdk::utilities::getLibraryName(TEST_ENGINE_REVISIONS_FIXTURE_NAME);
// NOLINTEND(bugprone-throwing-static-initialization)

using GetEngineRevisionsFn = hipdnnPluginStatus_t (*)(int64_t, const char**, const char**);

/// Loads a library through the production EnginePlugin constructor, which is protected.
class LoadedEnginePlugin : public EnginePlugin
{
public:
    explicit LoadedEnginePlugin(SharedLibrary&& lib)
        : EnginePlugin(std::move(lib))
    {
    }
};

/// Drives the real admission and clearing hooks, and counts the library fallback instead of
/// hashing a file.
class RevisionsEnginePluginManager : public EnginePluginManager
{
public:
    using EnginePluginManager::actionAfterAdding;
    using EnginePluginManager::actionAfterClearing;

    std::optional<std::string> fallback = std::string("build-id:0123abcd");
    mutable int fallbackCalls = 0;

protected:
    std::optional<std::string> libraryRevision(const EnginePlugin& /*plugin*/) const override
    {
        ++fallbackCalls;
        return fallback;
    }
};

/// Exposes the admission hook only; libraryRevision() keeps its production behaviour.
class AdmittingEnginePluginManager : public EnginePluginManager
{
public:
    using EnginePluginManager::actionAfterAdding;
};

/// A plugin declaring @p engineIds that reports @p reported through the revisions entry point
/// and declines every other engine.
std::shared_ptr<MockEnginePlugin>
    makeRevisionsPlugin(const std::vector<int64_t>& engineIds,
                        const std::vector<std::pair<int64_t, EngineRevisions>>& reported)
{
    auto plugin = std::make_shared<MockEnginePlugin>();
    EXPECT_CALL(*plugin, getAllEngineIds()).WillRepeatedly(::testing::Return(engineIds));
    EXPECT_CALL(*plugin, hasEngineRevisions()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*plugin, getEngineRevisions(::testing::_))
        .WillRepeatedly(::testing::Return(std::optional<EngineRevisions>()));
    for(const auto& [id, revisions] : reported)
    {
        EXPECT_CALL(*plugin, getEngineRevisions(id))
            .WillRepeatedly(::testing::Return(std::optional<EngineRevisions>(revisions)));
    }
    return plugin;
}

void expectRevisions(const EngineRevisions& actual,
                     const std::string& selector,
                     const std::string& codegen,
                     bool reported)
{
    EXPECT_EQ(actual.selector, selector);
    EXPECT_EQ(actual.codegen, codegen);
    EXPECT_EQ(actual.reported, reported);
}

} // namespace

// ---------------------------------------------------------------------------
// The generated entry point (EnginePluginImpl.inl), against the fixture binaries.
// ---------------------------------------------------------------------------

TEST(TestEngineRevisions, GeneratedEntryPointDeclinesWithoutTheContainerHook)
{
    const SharedLibrary library(CODEGEN_FIXTURE_PATH);
    auto* getRevisions
        = library.getSymbol<GetEngineRevisionsFn>("hipdnnEnginePluginGetEngineRevisions");
    ASSERT_NE(getRevisions, nullptr);

    const char* selector = nullptr;
    const char* codegen = nullptr;
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);

    // Both outputs are validated ahead of the container dispatch.
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, nullptr, &codegen),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, &selector, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST(TestEngineRevisions, GeneratedEntryPointForwardsToTheContainerHook)
{
    const SharedLibrary library(REVISIONS_FIXTURE_PATH);
    auto* getRevisions
        = library.getSymbol<GetEngineRevisionsFn>("hipdnnEnginePluginGetEngineRevisions");
    ASSERT_NE(getRevisions, nullptr);

    const char* selector = nullptr;
    const char* codegen = nullptr;
    ASSERT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(selector, nullptr);
    ASSERT_NE(codegen, nullptr);
    EXPECT_STREQ(selector, codegen_fixture::K_FIXTURE_SELECTOR_REVISION);
    EXPECT_STREQ(codegen, codegen_fixture::K_FIXTURE_CODEGEN_REVISION);

    // The container's own statuses pass through unchanged.
    EXPECT_EQ(getRevisions(0x1234, &selector, &codegen), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_FAILING_REVISIONS_ID, &selector, &codegen),
              HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);

    // NULL outputs never reach the container.
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, nullptr, &codegen),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(getRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID, &selector, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

// ---------------------------------------------------------------------------
// EnginePlugin, against the fixture binaries.
// ---------------------------------------------------------------------------

TEST(TestEngineRevisions, PluginReadsReportedRevisions)
{
    const LoadedEnginePlugin plugin(SharedLibrary{REVISIONS_FIXTURE_PATH});

    ASSERT_TRUE(plugin.hasEngineRevisions());
    const auto revisions = plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID);
    ASSERT_TRUE(revisions.has_value());
    expectRevisions(*revisions,
                    codegen_fixture::K_FIXTURE_SELECTOR_REVISION,
                    codegen_fixture::K_FIXTURE_CODEGEN_REVISION,
                    true);
}

TEST(TestEngineRevisions, PluginTreatsNullOrEmptyRevisionsAsNoneReported)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const LoadedEnginePlugin plugin(SharedLibrary{REVISIONS_FIXTURE_PATH});

    EXPECT_FALSE(plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_NULL_REVISIONS_ID));
    EXPECT_FALSE(plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_EMPTY_REVISIONS_ID));
    EXPECT_FALSE(plugin.getEngineRevisions(0x1234));

    // Each is a way to decline, not a failure.
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 0U) << recorder.getRecordedLogsAsString();
}

TEST(TestEngineRevisions, PluginLogsAFailingAnswerOncePerPlugin)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const LoadedEnginePlugin plugin(SharedLibrary{REVISIONS_FIXTURE_PATH});

    EXPECT_FALSE(plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_FAILING_REVISIONS_ID));
    EXPECT_FALSE(plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_FAILING_REVISIONS_ID));

    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 1U) << recorder.getRecordedLogsAsString();
    // The SDK routes the container's returned status through the plugin's last error.
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "getEngineRevisions failed"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestEngineRevisions, PluginWithoutTheContainerHookReportsNone)
{
    const LoadedEnginePlugin plugin(SharedLibrary{CODEGEN_FIXTURE_PATH});

    // The SDK generates the symbol unconditionally, so its presence promises nothing.
    EXPECT_TRUE(plugin.hasEngineRevisions());
    EXPECT_FALSE(plugin.getEngineRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID));
}

// ---------------------------------------------------------------------------
// EnginePluginManager, through real loads.
// ---------------------------------------------------------------------------

TEST(TestEngineRevisions, ManagerRecordsReportedRevisionsAtLoad)
{
    EnginePluginManager pluginManager;
    pluginManager.loadPlugins({REVISIONS_FIXTURE_DIR}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    ASSERT_EQ(pluginManager.getPlugins().size(), 1U);

    expectRevisions(pluginManager.engineRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID),
                    codegen_fixture::K_FIXTURE_SELECTOR_REVISION,
                    codegen_fixture::K_FIXTURE_CODEGEN_REVISION,
                    true);
}

TEST(TestEngineRevisions, ManagerFallsBackToThePluginLibraryIdentity)
{
    // The fixture carries no ELF build ID, so the fallback hashes it and memoizes the digest
    // in the process-wide cache. That cache reads its configuration on every call, so this
    // points it at a scratch root for the duration of the test; the directory outlives the
    // override.
    const auto cacheRoot = hipdnn_test_sdk::utilities::claimScratchDirectory("engine_revisions");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter cacheDir(
        "HIPDNN_CACHE_DIR", cacheRoot.path().string());

    EnginePluginManager pluginManager;
    pluginManager.loadPlugins({CODEGEN_FIXTURE_DIR}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    ASSERT_EQ(pluginManager.getPlugins().size(), 1U);

    const auto identity = cache::libraryRevisionFallback(
        cache::UnifiedCache::instance(), pluginManager.getPlugins().front()->libraryPath());
    ASSERT_TRUE(identity.has_value());

    expectRevisions(pluginManager.engineRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID),
                    "plugin:" + *identity,
                    "plugin:" + *identity,
                    false);
}

// ---------------------------------------------------------------------------
// EnginePluginManager admission, with mock plugins.
// ---------------------------------------------------------------------------

TEST(TestEngineRevisions, ManagerStoresReportedRevisionsWithoutTheFallback)
{
    const auto plugin = makeRevisionsPlugin({0x5150}, {{0x5150, {"sel-1", "gen-1", true}}});
    std::atomic<int> revisionQueries{0};
    // Supersedes the helper's repeatable answer, so a second read would fail the test.
    EXPECT_CALL(*plugin, getEngineRevisions(0x5150)).WillOnce([&revisionQueries](int64_t) {
        ++revisionQueries;
        return std::optional<EngineRevisions>(EngineRevisions{"sel-1", "gen-1", true});
    });

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    // Deferred at admission; queried once on first lookup and memoized after.
    EXPECT_EQ(revisionQueries.load(), 0);
    expectRevisions(pluginManager.engineRevisions(0x5150), "sel-1", "gen-1", true);
    EXPECT_EQ(revisionQueries.load(), 1);
    expectRevisions(pluginManager.engineRevisions(0x5150), "sel-1", "gen-1", true);
    EXPECT_EQ(revisionQueries.load(), 1);
    EXPECT_EQ(pluginManager.fallbackCalls, 0);
}

TEST(TestEngineRevisions, ManagerComputesTheFallbackOncePerPluginOnFirstUse)
{
    // One engine reports, two decline (as NULL or empty answers arrive from EnginePlugin).
    const auto plugin
        = makeRevisionsPlugin({0x5150, 0x5151, 0x5152}, {{0x5150, {"sel-1", "gen-1", true}}});
    std::atomic<int> queryCount{0};
    EXPECT_CALL(*plugin, getEngineRevisions(0x5150)).WillOnce([&queryCount](int64_t) {
        ++queryCount;
        return std::optional<EngineRevisions>(EngineRevisions{"sel-1", "gen-1", true});
    });
    EXPECT_CALL(*plugin, getEngineRevisions(0x5151)).WillOnce([&queryCount](int64_t) {
        ++queryCount;
        return std::optional<EngineRevisions>();
    });
    EXPECT_CALL(*plugin, getEngineRevisions(0x5152)).WillOnce([&queryCount](int64_t) {
        ++queryCount;
        return std::optional<EngineRevisions>();
    });

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    // Lazily: loading neither queries getEngineRevisions nor hashes the plugin library.
    EXPECT_EQ(queryCount.load(), 0);
    EXPECT_EQ(pluginManager.fallbackCalls, 0);

    for(int pass = 0; pass < 2; ++pass)
    {
        expectRevisions(pluginManager.engineRevisions(0x5151),
                        "plugin:build-id:0123abcd",
                        "plugin:build-id:0123abcd",
                        false);
        expectRevisions(pluginManager.engineRevisions(0x5152),
                        "plugin:build-id:0123abcd",
                        "plugin:build-id:0123abcd",
                        false);
    }
    expectRevisions(pluginManager.engineRevisions(0x5150), "sel-1", "gen-1", true);
    EXPECT_EQ(queryCount.load(), 3);
    EXPECT_EQ(pluginManager.fallbackCalls, 1);
}

TEST(TestEngineRevisions, ManagerDoesNotAskAPluginWithoutTheSymbol)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    EXPECT_CALL(*plugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{0x5150}));
    EXPECT_CALL(*plugin, hasEngineRevisions()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*plugin, getEngineRevisions(::testing::_)).Times(0);

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    expectRevisions(pluginManager.engineRevisions(0x5150),
                    "plugin:build-id:0123abcd",
                    "plugin:build-id:0123abcd",
                    false);
}

TEST(TestEngineRevisions, ManagerReturnsEmptyRevisionsWhenTheFallbackIsUnavailable)
{
    const auto plugin = makeRevisionsPlugin({0x5150}, {});

    RevisionsEnginePluginManager pluginManager;
    pluginManager.fallback = std::nullopt;
    pluginManager.actionAfterAdding(*plugin);

    // Callers treat this engine's results as uncacheable; the failure is remembered too.
    expectRevisions(pluginManager.engineRevisions(0x5150), "", "", false);
    expectRevisions(pluginManager.engineRevisions(0x5150), "", "", false);
    EXPECT_EQ(pluginManager.fallbackCalls, 1);
}

TEST(TestEngineRevisions, ManagerFallbackIsUnavailableForAPluginWithNoLibraryPath)
{
    // A mock plugin has no library, so the production fallback has nothing to identify.
    const auto plugin = makeRevisionsPlugin({0x5150}, {});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    expectRevisions(pluginManager.engineRevisions(0x5150), "", "", false);
}

TEST(TestEngineRevisions, ManagerHasNoRevisionsForEnginesThatAreNotLive)
{
    const int64_t sharedId = 0x5150;
    const auto first = makeRevisionsPlugin({sharedId}, {{sharedId, {"first", "first", true}}});
    const auto second = makeRevisionsPlugin({sharedId}, {});

    // The duplicate is dropped before its revisions are read.
    EXPECT_CALL(*second, getEngineRevisions(::testing::_)).Times(0);

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*first);
    pluginManager.actionAfterAdding(*second);

    expectRevisions(pluginManager.engineRevisions(sharedId), "first", "first", true);
    expectRevisions(pluginManager.engineRevisions(0x9999), "", "", false);
    EXPECT_EQ(pluginManager.fallbackCalls, 0);
}

TEST(TestEngineRevisions, ManagerForgetsRevisionsWhenCleared)
{
    const auto plugin = makeRevisionsPlugin({0x5150, 0x5151}, {{0x5150, {"sel", "gen", true}}});

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);
    std::ignore = pluginManager.engineRevisions(0x5151);
    ASSERT_EQ(pluginManager.fallbackCalls, 1);

    pluginManager.actionAfterClearing();
    expectRevisions(pluginManager.engineRevisions(0x5150), "", "", false);
    expectRevisions(pluginManager.engineRevisions(0x5151), "", "", false);

    // A reload reads the plugin afresh and recomputes its fallback rather than reusing a
    // memo keyed by an address a new plugin could occupy.
    pluginManager.fallback = std::string("build-id:feed");
    pluginManager.actionAfterAdding(*plugin);
    expectRevisions(pluginManager.engineRevisions(0x5150), "sel", "gen", true);
    expectRevisions(pluginManager.engineRevisions(0x5151),
                    "plugin:build-id:feed",
                    "plugin:build-id:feed",
                    false);
    EXPECT_EQ(pluginManager.fallbackCalls, 2);
}

TEST(TestEngineRevisions, ManagerConcurrentLookupQueriesPluginOnce)
{
    const auto plugin = makeRevisionsPlugin({0x5150, 0x5151}, {{0x5150, {"sel-c", "gen-c", true}}});
    std::atomic<int> reportedCalls{0};
    std::atomic<int> decliningCalls{0};
    EXPECT_CALL(*plugin, getEngineRevisions(0x5150)).WillOnce([&reportedCalls](int64_t) {
        ++reportedCalls;
        return std::optional<EngineRevisions>(EngineRevisions{"sel-c", "gen-c", true});
    });
    EXPECT_CALL(*plugin, getEngineRevisions(0x5151)).WillOnce([&decliningCalls](int64_t) {
        ++decliningCalls;
        return std::optional<EngineRevisions>();
    });

    RevisionsEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    std::mutex startMutex;
    std::condition_variable startCv;
    bool start = false;
    std::vector<std::thread> threads;
    threads.reserve(8);
    for(int i = 0; i < 8; ++i)
    {
        threads.emplace_back([&] {
            std::unique_lock<std::mutex> lock(startMutex);
            startCv.wait(lock, [&start] { return start; });
            lock.unlock();

            expectRevisions(pluginManager.engineRevisions(0x5150), "sel-c", "gen-c", true);
            expectRevisions(pluginManager.engineRevisions(0x5151),
                            "plugin:build-id:0123abcd",
                            "plugin:build-id:0123abcd",
                            false);
        });
    }
    {
        const std::lock_guard<std::mutex> lock(startMutex);
        start = true;
    }
    startCv.notify_all();
    for(auto& t : threads)
    {
        t.join();
    }

    EXPECT_EQ(reportedCalls.load(), 1);
    EXPECT_EQ(decliningCalls.load(), 1);
    EXPECT_EQ(pluginManager.fallbackCalls, 1);
}

TEST(TestEngineRevisions, ManagerReturnsEmptyRevisionsWhenPluginBinaryReplacedAfterLoad)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("engine_revisions_replaced");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter cacheDir(
        "HIPDNN_CACHE_DIR", (scratch.path() / "cache").string());

    const auto libName = hipdnn_data_sdk::utilities::getLibraryName(TEST_ENGINE_PLUGIN1_NAME);
    const auto copiedPlugin = scratch.path() / libName;
    const auto movedAside = scratch.path() / (libName + ".old");
    std::filesystem::copy_file(CODEGEN_FIXTURE_PATH, copiedPlugin);

    {
        EnginePluginManager pluginManager;
        pluginManager.loadPlugins({copiedPlugin}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        ASSERT_EQ(pluginManager.getPlugins().size(), 1U);

        // Move the loaded binary aside (supported even while mapped on Windows and POSIX) and
        // write a different file at the original path before the first engineRevisions() call.
        std::error_code ec;
        std::filesystem::rename(copiedPlugin, movedAside, ec);
        ASSERT_FALSE(ec) << ec.message();
        {
            std::ofstream out(copiedPlugin, std::ios::binary | std::ios::trunc);
            out << "replaced_plugin_binary_after_dlopen";
        }

        expectRevisions(
            pluginManager.engineRevisions(codegen_fixture::K_FIXTURE_ENGINE_ID), "", "", false);
    }
}
