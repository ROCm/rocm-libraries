// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#define HIPDNN_PLUGIN_STATIC_DEFINE

#include "ScopedBackendLogCapture.hpp"
#include "TestUtil.hpp"
#include <hipdnn_backend.h>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <test_plugins/TestPluginCommon.hpp>
#include <test_plugins/TestPluginConstants.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

/// @file IntegrationPluginCacheCallbacks.cpp
/// @brief RFC 0026 §11.3: the backend hands a plugin that exports hipdnnPluginSetCacheCallbacks
/// a working cache table once per load, and never to a second plugin with the same name. It also
/// reads each admitted engine's hipdnnEnginePluginGetEngineRevisions once at load (§7.1, §7.4).
namespace
{

using hipdnn_tests::ScopedBackendLogCapture;

/// What one loaded copy of the cache-callback fake saw.
struct Observed
{
    uint32_t setCount = 0;
    int32_t roundTrip = -1;
    uint32_t revisionQueries = 0;
};

Observed observe(const std::string& loadedPath)
{
    // Re-opening the loaded library returns the backend's copy, with its state.
    const ScopedTestPluginLibrary library(loadedPath);
    const auto getSetCount
        = library.requireSymbol<uint32_t (*)()>("hipdnnTestCacheCallbacksPluginGetSetCount");
    const auto getRoundTrip
        = library.requireSymbol<int32_t (*)()>("hipdnnTestCacheCallbacksPluginGetRoundTrip");
    const auto getRevisionQueries
        = library.requireSymbol<uint32_t (*)()>("hipdnnTestCacheCallbacksPluginGetRevisionQueries");
    return {getSetCount(), getRoundTrip(), getRevisionQueries()};
}

void resetPluginCounters(const std::string& pluginPath)
{
    const ScopedTestPluginLibrary library(pluginPath);
    const auto reset
        = library.requireSymbol<void (*)()>("hipdnnTestCacheCallbacksPluginResetCounters");
    reset();
}

class IntegrationPluginCacheCallbacks : public ::testing::Test
{
protected:
    void SetUp() override
    {
        resetEnginePluginPaths();
        resetPluginCounters(hipdnn_tests::plugin_constants::testCacheCallbacksPluginPath());
        resetPluginCounters(
            hipdnn_tests::plugin_constants::testCacheCallbacksDuplicatePluginPath());
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            EXPECT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
            _handle = nullptr;
        }
        resetEnginePluginPaths();
    }

    static void resetEnginePluginPaths()
    {
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
    }

    hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter _noPersistence{
        "HIPDNN_DISABLE_CACHE", "1"};
    hipdnnHandle_t _handle = nullptr;
};

TEST_F(IntegrationPluginCacheCallbacks, OnePluginPerNameGetsAWorkingTableOncePerLoad)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendLogCapture logCapture(
        hipdnn_test_sdk::utilities::IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
        HIPDNN_SEV_WARN,
        this);

    const std::array<const char*, 2> paths
        = {hipdnn_tests::plugin_constants::testCacheCallbacksPluginPath().c_str(),
           hipdnn_tests::plugin_constants::testCacheCallbacksDuplicatePluginPath().c_str()};
    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);

    const auto loaded = test_util::getLoadedPlugins(_handle);
    ASSERT_EQ(loaded.size(), 2U);

    std::vector<Observed> observed;
    observed.reserve(loaded.size());
    for(const auto& path : loaded)
    {
        observed.push_back(observe(path));
    }

    // Both copies report one plugin name, so whichever loaded first gets the table and the
    // other gets none.
    const auto& withTable = observed[0].setCount != 0 ? observed[0] : observed[1];
    const auto& withoutTable = observed[0].setCount != 0 ? observed[1] : observed[0];
    EXPECT_EQ(withTable.setCount, 1U);
    EXPECT_EQ(withTable.roundTrip, 1) << "a put then a get through the table did not round-trip";
    EXPECT_EQ(withoutTable.setCount, 0U);
    EXPECT_EQ(withoutTable.roundTrip, -1);

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "which an already-loaded plugin uses"))
        << "Expected a duplicate-name warning. Captured logs:\n"
        << recorder.getRecordedLogsAsString();

    // Revisions are per engine, not per plugin name: both copies' engines are admitted, so
    // each is asked once, at load, whether or not it got the table.
    EXPECT_EQ(withTable.revisionQueries, 1U);
    EXPECT_EQ(withoutTable.revisionQueries, 1U);
}

} // namespace
