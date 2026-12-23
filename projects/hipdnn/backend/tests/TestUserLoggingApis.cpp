// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "LastErrorTestUtils.hpp"
#include "hipdnn_backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ScopedResource.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <logging/Logging.hpp>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace hipdnn_test_sdk::utilities;
using hipdnn_backend::test_utilities::takeLastErrorString;

// Test fixture for backend user log callback API
class IntegrationBackendUserLoggingApis : public ::testing::Test
{
protected:
    hipdnnSeverity_t _originalLogLevel = HIPDNN_SEV_OFF;
    std::string _logFile;
    std::unique_ptr<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> _logLevelGuard;
    std::unique_ptr<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> _logFileGuard;

    void SetUp() override
    {
        _logLevelGuard
            = std::make_unique<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter>(
                "HIPDNN_LOG_LEVEL");
        _logFileGuard
            = std::make_unique<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter>(
                "HIPDNN_LOG_FILE");

        // Save original log level
        ASSERT_EQ(hipdnnBackendGetGlobalLogLevel_ext(&_originalLogLevel), HIPDNN_STATUS_SUCCESS);

        // Clear any previous callback (may fail if not registered — that's OK)
        setIsolatedUserCallback(HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC);

        // These tests use hipdnnCreate/hipdnnDestroy only as backend log sources.
        // Force an empty absolute plugin search path so superbuild provider plugins
        // do not turn logging API tests into provider lifecycle stress tests.
        isolatePluginLoadingForLoggingTests();
    }

    void TearDown() override
    {
        // Clear callback after each test (may fail if not registered — that's OK)
        setIsolatedUserCallback(HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC);

        // Restore original log level
        ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(_originalLogLevel), HIPDNN_STATUS_SUCCESS);

        _logLevelGuard.reset();
        _logFileGuard.reset();

        restoreDefaultPluginLoading();

        // Clean up any test log file
        if(!_logFile.empty())
        {
            std::remove(_logFile.c_str());
        }
    }

    static void isolatePluginLoadingForLoggingTests()
    {
        // hipdnnSet*PluginPaths_ext only dereferences pluginPaths when numPaths > 0.
        // numPaths == 0 maps to an empty path vector; ABSOLUTE mode then suppresses
        // default provider discovery for handle creation in this fixture.
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
    }

    static void restoreDefaultPluginLoading()
    {
        // ADDITIVE mode with an empty path vector restores normal default discovery.
        EXPECT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
                  HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
                  HIPDNN_STATUS_SUCCESS);
    }

    // Set the isolated user callback. Returns the status without asserting.
    hipdnnStatus_t setIsolatedUserCallback(hipdnnSeverity_t minLevel, hipdnnLogCallbackMode_t mode)
    {
        return hipdnnSetUserLogCallback_ext(
            IsolatedLogRecorder::getIsolatedUserRecordingCallback(), minLevel, mode, this);
    }

    // Register/update/unregister the isolated user callback. Asserts success.
    void registerIsolatedCallback(hipdnnSeverity_t minLevel, hipdnnLogCallbackMode_t mode)
    {
        ASSERT_EQ(setIsolatedUserCallback(minLevel, mode), HIPDNN_STATUS_SUCCESS);
    }
};

constexpr auto ASYNC_LOG_TIMEOUT = std::chrono::seconds(10);
constexpr auto NEGATIVE_ASSERT_TIMEOUT = std::chrono::milliseconds(100);

// Test: User callback receives backend logs
TEST_F(IntegrationBackendUserLoggingApis, UserCallbackReceivesLogs)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register test recording callback
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger backend logging by creating a handle
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver the expected log
    EXPECT_TRUE(recorder.waitForLogsContaining({"API success: [hipdnnCreate]"}, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for log containing 'API success: [hipdnnCreate]'\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    // Backend should log handle creation
    EXPECT_TRUE(recorder.hasLogContaining("API success: [hipdnnCreate]"));

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
}

// Test: Unregister callback with SEV_OFF stops log capture
TEST_F(IntegrationBackendUserLoggingApis, UnregisterWithSevOffStopsCapture)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register callback
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger some logging
    const auto countBefore = recorder.getRecordedLogCount();
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver logs
    EXPECT_TRUE(recorder.waitForLogCount(countBefore + 1, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for log count to reach " << (countBefore + 1) << "\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    const size_t logsAfterCreate = recorder.getRecordedLogCount();
    EXPECT_GT(logsAfterCreate, 0);

    // Unregister callback with SEV_OFF
    registerIsolatedCallback(HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC);
    const size_t logsAfterRemovingCallback = recorder.getRecordedLogCount();

    // Further operations should not be captured
    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Wait briefly to confirm no async logs arrive (expected to timeout)
    EXPECT_FALSE(recorder.waitForLogCount(logsAfterRemovingCallback + 1, NEGATIVE_ASSERT_TIMEOUT))
        << "Unexpected log received after unregistering callback\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    // Log count should not increase
    const size_t finalLogs = recorder.getRecordedLogCount();
    EXPECT_EQ(finalLogs, logsAfterRemovingCallback);
}

// Test: Sync callback executes immediately
TEST_F(IntegrationBackendUserLoggingApis, SyncCallbackImmediate)
{
    SKIP_IF_NO_DEVICES();
    const auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register callback in SYNC mode
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger logging
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Sync: logs should be available immediately without delay
    EXPECT_GT(recorder.getRecordedLogCount(), 0);

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
}

// Test: Null userHandle is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsNullHandle)
{
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    const auto status
        = hipdnnSetUserLogCallback_ext(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                       HIPDNN_SEV_INFO,
                                       HIPDNN_LOG_CALLBACK_ASYNC,
                                       nullptr);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: Null callback is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsNullCallback)
{
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    const auto status
        = hipdnnSetUserLogCallback_ext(nullptr, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, this);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: Invalid mode is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsInvalidMode)
{
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    const auto invalidMode = static_cast<hipdnnLogCallbackMode_t>(999);
    const auto status
        = hipdnnSetUserLogCallback_ext(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                       HIPDNN_SEV_INFO,
                                       invalidMode,
                                       this);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: Removing a callback that is not registered is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsRemovingUnregisteredCallback)
{
    int unregisteredHandle = 0;
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    const auto status
        = hipdnnSetUserLogCallback_ext(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                       HIPDNN_SEV_OFF,
                                       HIPDNN_LOG_CALLBACK_SYNC,
                                       &unregisteredHandle);
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: An invalid global log level is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsInvalidGlobalLogLevel)
{
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    EXPECT_EQ(hipdnnBackendSetGlobalLogLevel_ext(static_cast<hipdnnSeverity_t>(99)),
              HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: A null output for the global log level is rejected with a reason
TEST_F(IntegrationBackendUserLoggingApis, RejectsNullGlobalLogLevelOutput)
{
    takeLastErrorString(); // Clear an error left by an earlier call on this thread

    EXPECT_EQ(hipdnnBackendGetGlobalLogLevel_ext(nullptr), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_FALSE(takeLastErrorString().empty());
}

// Test: Callback respects log level filtering
TEST_F(IntegrationBackendUserLoggingApis, CallbackRespectsLogLevel)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withCurrentLevel();

    // Set log level to ERROR (filters out INFO and WARN)
    hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_ERROR);

    // Register test recording callback at INFO (but global level is ERROR)
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);

    // Trigger backend logging
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Wait briefly to confirm no logs arrive (expected to timeout)
    EXPECT_FALSE(recorder.waitForLogCount(1, NEGATIVE_ASSERT_TIMEOUT))
        << "Unexpected log received despite global level filtering\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    // INFO logs should be filtered out by global level check
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_INFO), 0);
}

namespace
{
// An ASYNC user callback that parks the logger's worker thread inside it until released,
// so messages logged meanwhile stay queued.
struct WorkerBlocker
{
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false;
    bool released = false;

    static void callback(hipdnnUserLogCallbackHandle_t userHandle,
                         hipdnnSeverity_t /*severity*/,
                         const char* /*message*/)
    {
        auto* self = static_cast<WorkerBlocker*>(userHandle);
        std::unique_lock<std::mutex> lock(self->mutex);
        self->entered = true;
        self->cv.notify_all();
        self->cv.wait(lock, [self] { return self->released; });
    }

    bool waitUntilEntered(std::chrono::seconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [this] { return entered; });
    }

    void release()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        released = true;
        cv.notify_all();
    }
};

// Frees the worker and unregisters the blocking callback however the test exits; a worker
// still parked in the callback would hang the unregister.
class WorkerBlockerGuard
{
public:
    explicit WorkerBlockerGuard(WorkerBlocker& blocker)
        : _blocker(blocker)
    {
    }

    ~WorkerBlockerGuard()
    {
        _blocker.release();
        hipdnnSetUserLogCallback_ext(
            &WorkerBlocker::callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, &_blocker);
    }

    WorkerBlockerGuard(const WorkerBlockerGuard&) = delete;
    WorkerBlockerGuard& operator=(const WorkerBlockerGuard&) = delete;
    WorkerBlockerGuard(WorkerBlockerGuard&&) = delete;
    WorkerBlockerGuard& operator=(WorkerBlockerGuard&&) = delete;

private:
    WorkerBlocker& _blocker;
};
} // namespace

// Test: An ASYNC callback does not receive a message that was logged before it registered,
// even when the worker thread dispatches that message after the registration
TEST_F(IntegrationBackendUserLoggingApis, AsyncCallbackSkipsMessagesLoggedBeforeRegistration)
{
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Park the worker thread inside a first callback.
    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    // This message is queued behind the parked worker, so it is dispatched only after the
    // recording callback below is registered.
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "logged before registration");

    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "logged after registration");

    blocker.release();

    // Messages are dispatched in order, so once the later one arrived the earlier one has
    // been dispatched too.
    EXPECT_TRUE(recorder.waitForLogsContaining({"logged after registration"}, ASYNC_LOG_TIMEOUT))
        << "Recorded logs:\n"
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining("logged before registration"))
        << "Recorded logs:\n"
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining("park the worker"))
        << "Recorded logs:\n"
        << recorder.getRecordedLogsAsString();
}

// Test: Update callback level
TEST_F(IntegrationBackendUserLoggingApis, UpdateCallbackLevel)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register callback at INFO
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger logging
    const auto countBeforeCreate = recorder.getRecordedLogCount();
    hipdnnHandle_t handle1 = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle1), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver logs
    EXPECT_TRUE(recorder.waitForLogCount(countBeforeCreate + 1, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for log count to reach " << (countBeforeCreate + 1)
        << "\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();
    EXPECT_GT(recorder.getRecordedLogCount(), 0);

    // Update callback to WARN level (same callback, same handle, different level)
    registerIsolatedCallback(HIPDNN_SEV_WARN, HIPDNN_LOG_CALLBACK_ASYNC);

    // Capture count after level change — the only point where it's guaranteed
    // that no more INFO-level logs will be delivered via the callback
    const size_t logsAfterLevelChange = recorder.getRecordedLogCount();

    // Trigger more logging - INFO logs should now be filtered at sink level
    hipdnnHandle_t handle2 = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle2), HIPDNN_STATUS_SUCCESS);

    // Wait briefly for any potential WARN+ logs to arrive before checking count
    // (not a strict negative assertion — WARN/ERROR logs from hipdnnCreate may arrive)
    (void)recorder.waitForLogCount(logsAfterLevelChange + 1, NEGATIVE_ASSERT_TIMEOUT);
    const size_t afterUpdate = recorder.getRecordedLogCount();

    // Only WARN+ logs should be captured now — INFO should be filtered
    EXPECT_LE(afterUpdate - logsAfterLevelChange, 1); // May get at most 1 WARN/ERROR log

    ASSERT_EQ(hipdnnDestroy(handle1), HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnDestroy(handle2), HIPDNN_STATUS_SUCCESS);
}

// Test: Async callback queues logs
TEST_F(IntegrationBackendUserLoggingApis, AsyncCallbackQueued)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register callback in ASYNC mode
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger logging
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver the expected log
    EXPECT_TRUE(recorder.waitForLogsContaining({"API success: [hipdnnCreate]"}, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for log containing 'API success: [hipdnnCreate]'\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    EXPECT_GT(recorder.getRecordedLogCount(), 0);
    EXPECT_TRUE(recorder.hasLogContaining("API success: [hipdnnCreate]"));
}

// Test: Callback that throws exception is handled
TEST_F(IntegrationBackendUserLoggingApis, CallbackThrowsException)
{
    SKIP_IF_NO_DEVICES();
    // Callback that throws exception
    static bool s_shouldThrow = true;
    const auto throwingCallback = [](hipdnnUserLogCallbackHandle_t, hipdnnSeverity_t, const char*) {
        if(s_shouldThrow)
        {
            throw std::runtime_error("Test exception from callback");
        }
    };

    int handleToken = 0;
    s_shouldThrow = true;

    // Set throwing callback
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  throwingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &handleToken),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger logging - should not crash despite exception
    hipdnnHandle_t handle = nullptr;
    EXPECT_NO_THROW(hipdnnCreate(&handle));

    // Cleanup
    s_shouldThrow = false;
    if(handle != nullptr)
    {
        hipdnnDestroy(handle);
    }

    // Remove callback
    hipdnnSetUserLogCallback_ext(
        throwingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, &handleToken);
}

// Test: Synchronous guarantee on unregister
TEST_F(IntegrationBackendUserLoggingApis, SyncGuaranteeOnUnregister)
{
    SKIP_IF_NO_DEVICES();
    // Track callback invocations
    static std::atomic<int> s_callbackCount{0};
    static std::atomic<bool> s_callbackActive{false};
    static std::mutex s_callbackMtx;
    static std::condition_variable s_callbackCv;

    const auto trackingCallback = [](hipdnnUserLogCallbackHandle_t, hipdnnSeverity_t, const char*) {
        s_callbackActive.store(true);
        s_callbackCount.fetch_add(1);
        s_callbackCv.notify_all();
        // Simulate some work
        std::this_thread::sleep_for(std::chrono::microseconds(10));
        s_callbackActive.store(false);
    };

    int handleToken = 0;
    s_callbackCount.store(0);
    s_callbackActive.store(false);

    // Register async callback
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  trackingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &handleToken),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Generate many log messages to fill async queue
    hipdnnHandle_t handle = nullptr;
    for(int i = 0; i < 100; ++i)
    {
        hipdnnCreate(&handle);
        if(handle != nullptr)
        {
            hipdnnDestroy(handle);
        }
    }

    // Unregister with SEV_OFF - should provide synchronous guarantee
    hipdnnSetUserLogCallback_ext(
        trackingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, &handleToken);

    // Take snapshot AFTER unregister to avoid race with async queue processing
    const int countAfterUnregister = s_callbackCount.load();

    // After unregister returns, callback should NOT be active
    EXPECT_FALSE(s_callbackActive.load()) << "Callback should not be active after unregister";

    // Generate more logs - callback should NOT receive them
    for(int i = 0; i < 10; ++i)
    {
        hipdnnCreate(&handle);
        if(handle != nullptr)
        {
            hipdnnDestroy(handle);
        }
    }

    // Wait briefly to confirm no new callbacks arrive (expected to timeout)
    {
        std::unique_lock<std::mutex> lock(s_callbackMtx);
        s_callbackCv.wait_for(lock, NEGATIVE_ASSERT_TIMEOUT, [&] {
            return s_callbackCount.load() > countAfterUnregister;
        });
    }

    // Count should not have increased after unregister
    EXPECT_EQ(s_callbackCount.load(), countAfterUnregister)
        << "No new callbacks should execute after unregister";
}

// Test: Switch between sync and async mode
TEST_F(IntegrationBackendUserLoggingApis, SwitchBetweenSyncAndAsync)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Start with SYNC mode
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Sync: logs immediately available
    const size_t syncLogs = recorder.getRecordedLogCount();
    EXPECT_GT(syncLogs, 0);

    // Update to ASYNC mode (same callback, same handle, different mode)
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver logs
    EXPECT_TRUE(recorder.waitForLogCount(syncLogs + 1, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for async log delivery\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();
    const size_t asyncLogs = recorder.getRecordedLogCount();
    EXPECT_GT(asyncLogs, syncLogs);
}

// Test: Switch from async to sync mode
TEST_F(IntegrationBackendUserLoggingApis, SwitchBetweenAsyncAndSync)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Start with ASYNC mode
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    const auto countBefore = recorder.getRecordedLogCount();
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callback to deliver logs
    EXPECT_TRUE(recorder.waitForLogCount(countBefore + 1, ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for async log delivery\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();
    const size_t asyncLogs = recorder.getRecordedLogCount();
    EXPECT_GT(asyncLogs, 0);

    // Update to SYNC mode (same callback, same handle, different mode)
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC);

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Sync: logs immediately available
    const size_t afterSwitch = recorder.getRecordedLogCount();
    EXPECT_GT(afterSwitch, asyncLogs);
}

// Test: Duplicate registration updates existing
TEST_F(IntegrationBackendUserLoggingApis, DuplicateUpdatesExisting)
{
    SKIP_IF_NO_DEVICES();
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    // Register callback at INFO
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Register again with same callback and handle but different level
    // This should UPDATE, not create second registration
    registerIsolatedCallback(HIPDNN_SEV_WARN, HIPDNN_LOG_CALLBACK_SYNC);

    recorder.clearLogs();

    // Trigger INFO level log
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Wait briefly to confirm no INFO logs arrive (expected to timeout)
    EXPECT_FALSE(recorder.waitForLogCount(1, NEGATIVE_ASSERT_TIMEOUT))
        << "Unexpected log received after updating callback level\nRecorded logs:\n"
        << recorder.getRecordedLogsAsString();

    // Should NOT receive INFO logs (updated to WARN)
    // If there were 2 registrations, we'd get logs from the first one
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_INFO), 0)
        << "Should not receive INFO logs after update to WARN level.\n"
        << "Captured logs:\n"
        << recorder.getRecordedLogsAsString();

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
}

// Test: Concurrent logging with user callback toggle between registered and unregistered
TEST_F(IntegrationBackendUserLoggingApis, ConcurrentLoggingWithCallbackToggle)
{
    SKIP_IF_NO_DEVICES();
    // Redirect default logging to file to avoid console spam when callback is disabled
    _logFile = "concurrent_user_callback_toggle_test.log";
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", _logFile.c_str());

    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    constexpr int NUM_LOGGER_THREADS = 4;
    std::mutex mutex;
    std::condition_variable cvStart; // Main -> logger threads: start/stop signals
    std::condition_variable cvProgress; // Logger threads -> main: iteration progress
    bool startFlag = false;
    bool stopFlag = false;
    uint64_t iterationCount = 0;
    int threadsReady = 0;
    std::vector<std::thread> threads;
    threads.reserve(NUM_LOGGER_THREADS);

    constexpr auto THREAD_SYNC_TIMEOUT = std::chrono::seconds(10);

    // Helper to wait until at least one log-generating thread has completed a full loop.
    const auto waitForIterations
        = [&](uint64_t snapshot) {
              std::unique_lock<std::mutex> lock(mutex);
              // The iteration count will need to increment by the number of threads plus one
              // to ensure that at least one thread ran through the log generating section of code.
              const uint64_t targetCount = snapshot + static_cast<uint64_t>(NUM_LOGGER_THREADS) + 1;
              const bool completed = cvProgress.wait_for(
                  lock, THREAD_SYNC_TIMEOUT, [&] { return iterationCount >= targetCount; });
              EXPECT_TRUE(completed)
                  << "Timeout waiting for log-generating threads to complete iterations";
              return iterationCount;
          };

    // Register the user callback and set log level
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Create threads that generate logs by repeated create/destroy of hipDNN handles
    for(int i = 0; i < NUM_LOGGER_THREADS; ++i)
    {
        threads.emplace_back([&]() {
            {
                std::unique_lock<std::mutex> lock(mutex);
                ++threadsReady;
                cvProgress.notify_one(); // Notify main thread that this thread is ready
                cvStart.wait(lock, [&] { return startFlag; }); // Wait for start.
            }

            hipdnnHandle_t handle = nullptr;

            while(true)
            {
                if(handle == nullptr)
                {
                    hipdnnCreate(&handle);
                }
                else
                {
                    hipdnnDestroy(handle);
                    handle = nullptr;
                }

                {
                    const std::lock_guard<std::mutex> lock(mutex);
                    ++iterationCount;
                    if(stopFlag && handle == nullptr)
                    {
                        cvProgress.notify_all();
                        break;
                    }
                }
                cvProgress.notify_all();
            }
        });
    }

    // Wait for all log-generating threads to be ready, then start them
    {
        std::unique_lock<std::mutex> lock(mutex);
        const bool allReady = cvProgress.wait_for(
            lock, THREAD_SYNC_TIMEOUT, [&] { return threadsReady == NUM_LOGGER_THREADS; });
        ASSERT_TRUE(allReady) << "Timeout waiting for log-generating threads to become ready";
        startFlag = true;
    }
    cvStart.notify_all();

    // Control thread behavior: toggle callback on and off
    constexpr int NUM_CYCLES = 8;
    constexpr auto LOG_WAIT_TIMEOUT = std::chrono::milliseconds(500);

    for(int cycle = 0; cycle < NUM_CYCLES; ++cycle)
    {
        // Use async mode for even cycles, sync mode for odd cycles
        const auto mode = (cycle % 2 == 0) ? HIPDNN_LOG_CALLBACK_ASYNC : HIPDNN_LOG_CALLBACK_SYNC;

        // With callback registered - logs should be captured
        registerIsolatedCallback(HIPDNN_SEV_INFO, mode);

        const size_t countBefore = recorder.getRecordedLogCount();
        uint64_t iterSnapshot;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            iterSnapshot = iterationCount;
        }
        waitForIterations(iterSnapshot);

        // For async mode, wait for logs to be delivered from the queue.
        // For sync mode, logs are immediate so no wait needed.
        if(mode == HIPDNN_LOG_CALLBACK_ASYNC)
        {
            const bool logReceived = recorder.waitForLogCount(countBefore + 1, LOG_WAIT_TIMEOUT);
            EXPECT_TRUE(logReceived)
                << "Timed out waiting for logs (cycle " << cycle
                << ", mode=" << (mode == HIPDNN_LOG_CALLBACK_ASYNC ? "async" : "sync") << ")";
        }

        const size_t countAfterEnabled = recorder.getRecordedLogCount();
        EXPECT_GT(countAfterEnabled, countBefore)
            << "Log count should increase when callback is registered (cycle " << cycle
            << ", mode=" << (mode == HIPDNN_LOG_CALLBACK_ASYNC ? "async" : "sync") << ")";

        // With callback unregistered (SEV_OFF) - logs should NOT be captured
        registerIsolatedCallback(HIPDNN_SEV_OFF, mode);

        const size_t countBeforeDisabled = recorder.getRecordedLogCount();
        uint64_t iterSnapshotDisabled;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            iterSnapshotDisabled = iterationCount;
        }
        waitForIterations(iterSnapshotDisabled);

        // For async mode, a short wait for any potential logs to arrive.
        if(mode == HIPDNN_LOG_CALLBACK_ASYNC)
        {
            EXPECT_FALSE(recorder.waitForLogCount(countBeforeDisabled + 1, NEGATIVE_ASSERT_TIMEOUT))
                << "Unexpected log received after disabling callback\nRecorded logs:\n"
                << recorder.getRecordedLogsAsString();
        }

        const size_t countAfterDisabled = recorder.getRecordedLogCount();
        EXPECT_EQ(countAfterDisabled, countBeforeDisabled)
            << "Log count should NOT increase when callback is unregistered (cycle " << cycle
            << ", mode=" << (mode == HIPDNN_LOG_CALLBACK_ASYNC ? "async" : "sync") << ")";
    }

    // Stop all threads - logger threads will see stopFlag after destroying their handle
    {
        const std::lock_guard<std::mutex> lock(mutex);
        stopFlag = true;
    }
    for(auto& t : threads)
    {
        t.join();
    }

    // Final verification - total logs should be > 0
    EXPECT_GT(recorder.getRecordedLogCount(), 0);
}

// Test: Reentrant logging from sync callback is prevented (no stack overflow)
TEST_F(IntegrationBackendUserLoggingApis, ReentrantLoggingPrevented)
{
    SKIP_IF_NO_DEVICES();
    // Counter to track recursive attempts
    std::atomic<int> recursiveAttempts{0};
    std::atomic<int> callbackInvocations{0};

    // Create a callback that tries to log (which would cause infinite recursion without fix)
    struct RecursiveContext
    {
        std::atomic<int>* attempts;
        std::atomic<int>* invocations;
    };

    RecursiveContext recursiveCtx{&recursiveAttempts, &callbackInvocations};

    const auto recursiveCallback = [](hipdnnUserLogCallbackHandle_t userHandle,
                                      hipdnnSeverity_t /*severity*/,
                                      const char* /*message*/) {
        auto* ctx = static_cast<RecursiveContext*>(userHandle);

        // Count this invocation
        ctx->invocations->fetch_add(1);

        // Try to log from within the callback
        // Without the fix, this would cause infinite recursion and stack overflow
        // With the fix, recursion is detected and the recursive log is dropped
        HIPDNN_BACKEND_LOG_INFO("Recursive log attempt");
        ctx->attempts->fetch_add(1);
    };

    // Register the recursive callback in SYNC mode (where recursion is most problematic)
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  recursiveCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &recursiveCtx),
              HIPDNN_STATUS_SUCCESS);

    // Set log level to INFO to enable logging
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Trigger logging by creating a hipDNN handle (generates backend logs)
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Verify the callback was invoked at least once
    const int invocations = callbackInvocations.load();
    EXPECT_GT(invocations, 0) << "Callback should be invoked for backend logs";

    // Verify recursive attempts were made
    const int attempts = recursiveAttempts.load();
    EXPECT_GT(attempts, 0) << "Should have attempted recursive logging";

    // Invocations should equal attempts (if recursion was NOT prevented there would
    // be more invocations than attempts, but more likely a stack overflow)
    EXPECT_EQ(invocations, attempts);

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  recursiveCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, &recursiveCtx),
              HIPDNN_STATUS_SUCCESS);
}

namespace
{
// A callback that calls a hipDNN API function, which logs, for every message it receives.
struct ReentrantCallback
{
    // Without re-entry protection every call from the callback produces a new message for the
    // same callback. Not calling hipDNN past this limit ends that loop, so the test fails
    // instead of running forever.
    static constexpr size_t MAX_REENTRIES = 1000;

    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::string> messages;

    static void callback(hipdnnUserLogCallbackHandle_t userHandle,
                         hipdnnSeverity_t /*severity*/,
                         const char* message)
    {
        auto* self = static_cast<ReentrantCallback*>(userHandle);
        size_t received = 0;
        {
            const std::lock_guard<std::mutex> lock(self->mutex);
            self->messages.emplace_back(message);
            received = self->messages.size();
        }
        if(received <= MAX_REENTRIES)
        {
            hipdnnGetErrorString(HIPDNN_STATUS_SUCCESS);
        }
        self->cv.notify_all();
    }

    bool waitForMessageCount(size_t count, std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&] { return messages.size() >= count; });
    }

    std::vector<std::string> received()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        return messages;
    }
};

// Unregisters a callback however the test exits.
auto removeCallbackOnExit(hipdnnUserLogCallback_t callback,
                          hipdnnUserLogCallbackHandle_t userHandle)
{
    return hipdnn_data_sdk::utilities::ScopedResource<hipdnnUserLogCallbackHandle_t>(
        userHandle, [callback](hipdnnUserLogCallbackHandle_t handle) {
            hipdnnSetUserLogCallback_ext(
                callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, handle);
        });
}

// Runs as the statement of a threadsafe death test, in a fresh process, because a deadlocked
// logger can be neither recovered nor shut down. Parks the worker in a callback, fills the
// message queue behind it, then lets the callback call hipDNN. Exits with 0 when every
// logging thread finishes.
[[noreturn]] void logFromAsyncCallbackWithFullQueue()
{
    constexpr int QUEUE_CAPACITY = 8192;
    constexpr int THREAD_COUNT = 4;
    constexpr int MESSAGES_PER_THREAD = 3000;
    static_assert(THREAD_COUNT * MESSAGES_PER_THREAD > QUEUE_CAPACITY);

    struct State
    {
        WorkerBlocker blocker;
        std::atomic<int> queued{0};
        std::atomic<int> finishedThreads{0};
    } state;

    const auto callback = [](hipdnnUserLogCallbackHandle_t userHandle,
                             hipdnnSeverity_t severity,
                             const char* message) {
        // Returns at once after the blocker was released
        WorkerBlocker::callback(&static_cast<State*>(userHandle)->blocker, severity, message);
        hipdnnGetErrorString(HIPDNN_STATUS_SUCCESS);
    };

    const auto waitFor = [](const auto& condition) {
        const auto deadline = std::chrono::steady_clock::now() + ASYNC_LOG_TIMEOUT;
        while(!condition())
        {
            if(std::chrono::steady_clock::now() > deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };

    if(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO) != HIPDNN_STATUS_SUCCESS
       || hipdnnSetUserLogCallback_ext(callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &state)
              != HIPDNN_STATUS_SUCCESS)
    {
        std::_Exit(2);
    }
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    if(!state.blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT))
    {
        std::_Exit(3);
    }

    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    for(int i = 0; i < THREAD_COUNT; ++i)
    {
        threads.emplace_back([&state]() {
            for(int j = 0; j < MESSAGES_PER_THREAD; ++j)
            {
                hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "fill the queue");
                state.queued.fetch_add(1);
            }
            state.finishedThreads.fetch_add(1);
        });
    }
    if(!waitFor([&] { return state.queued.load() >= QUEUE_CAPACITY; }))
    {
        std::_Exit(4);
    }
    // Verify the queue actually filled and blocked the producers at QUEUE_CAPACITY.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if(state.queued.load() > QUEUE_CAPACITY)
    {
        std::_Exit(6);
    }

    state.blocker.release();
    if(!waitFor([&] { return state.finishedThreads.load() == THREAD_COUNT; }))
    {
        std::_Exit(5); // Deadlock: the worker waits for space in the queue that it drains
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
    std::_Exit(0);
}

// Runs in a fresh process with HIPDNN_LOG_FILE already set so the logger writes to a known file
// and flushes it cleanly on std::exit(0).
[[noreturn]] void logFromAsyncCallbackToFile()
{
    ReentrantCallback reentrant;
    if(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO) != HIPDNN_STATUS_SUCCESS
       || hipdnnSetUserLogCallback_ext(
              &ReentrantCallback::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &reentrant)
              != HIPDNN_STATUS_SUCCESS)
    {
        std::exit(2);
    }

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "outer message");
    if(!reentrant.waitForMessageCount(1, ASYNC_LOG_TIMEOUT))
    {
        std::exit(3);
    }

    hipdnnSetUserLogCallback_ext(
        &ReentrantCallback::callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, &reentrant);
    std::exit(0);
}
} // namespace

// Test: An ASYNC callback that calls hipDNN receives each message once, and the messages of
// its own calls never reach it
TEST_F(IntegrationBackendUserLoggingApis, AsyncCallbackCallingHipdnnDoesNotLoop)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    ReentrantCallback reentrant;
    const auto remover = removeCallbackOnExit(&ReentrantCallback::callback, &reentrant);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &ReentrantCallback::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &reentrant),
        HIPDNN_STATUS_SUCCESS);

    // Registering must not log to the new callback.
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "first message");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "second message");
    ASSERT_TRUE(reentrant.waitForMessageCount(2, ASYNC_LOG_TIMEOUT));

    // Idle: nothing else may arrive
    EXPECT_FALSE(reentrant.waitForMessageCount(3, NEGATIVE_ASSERT_TIMEOUT));
    EXPECT_THAT(reentrant.received(),
                ::testing::ElementsAre(::testing::HasSubstr("first message"),
                                       ::testing::HasSubstr("second message")));

    // The worker thread still delivers messages logged after a re-entrant call
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "third message");
    ASSERT_TRUE(reentrant.waitForMessageCount(3, ASYNC_LOG_TIMEOUT));
    EXPECT_THAT(reentrant.received().back(), ::testing::HasSubstr("third message"));
}

// Test: The messages of hipDNN calls made in an ASYNC callback reach no other callback, while
// every callback still receives the original message
TEST_F(IntegrationBackendUserLoggingApis, AsyncCallbackCallingHipdnnDoesNotReachOtherCallbacks)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    ReentrantCallback async1;
    ReentrantCallback async2;
    ReentrantCallback sync;
    const auto remover1 = removeCallbackOnExit(&ReentrantCallback::callback, &async1);
    const auto remover2 = removeCallbackOnExit(&ReentrantCallback::callback, &async2);
    const auto remover3 = removeCallbackOnExit(&ReentrantCallback::callback, &sync);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &ReentrantCallback::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &async1),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &ReentrantCallback::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &async2),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &ReentrantCallback::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &sync),
              HIPDNN_STATUS_SUCCESS);

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "only message");

    for(auto* recorded : {&async1, &async2, &sync})
    {
        ASSERT_TRUE(recorded->waitForMessageCount(1, ASYNC_LOG_TIMEOUT));
    }
    for(auto* recorded : {&async1, &async2, &sync})
    {
        EXPECT_FALSE(recorded->waitForMessageCount(2, NEGATIVE_ASSERT_TIMEOUT));
        EXPECT_THAT(recorded->received(),
                    ::testing::ElementsAre(::testing::HasSubstr("only message")));
    }
}

// Test: A thread can log while an ASYNC callback is running; only calls made in the callback
// are dropped
TEST_F(IntegrationBackendUserLoggingApis, OtherThreadsLogWhileAsyncCallbackRuns)
{
    auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    registerIsolatedCallback(HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "logged during the callback");
    blocker.release();

    EXPECT_TRUE(recorder.waitForLogsContaining({"logged during the callback"}, ASYNC_LOG_TIMEOUT))
        << "Recorded logs:\n"
        << recorder.getRecordedLogsAsString();
}

// Test: An ASYNC callback that calls hipDNN while the message queue is full does not block the
// worker thread that drains the queue
TEST_F(IntegrationBackendUserLoggingApis, AsyncCallbackCallingHipdnnWithFullQueueDoesNotDeadlock)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // EXPECT_EXIT expands to a switch over AssumeRole() carrying no default label. The
    // diagnostic is attributed to this expansion site rather than to the GoogleTest
    // header, so -isystem does not suppress it and -Werror makes it fatal.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch-default"
    EXPECT_EXIT(logFromAsyncCallbackWithFullQueue(), testing::ExitedWithCode(0), "");
#pragma clang diagnostic pop
}

// Test: Messages logged from an ASYNC callback go to stderr with the recursion warning and
// severity, and are not written to HIPDNN_LOG_FILE
TEST(TestBackendUserLoggingApisFreshProcess, AsyncCallbackNestedMessageGoesToStderrNotLogFile)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // The child runs this test body again, so it takes the path from the parent.
    constexpr const char* PATH_ENV = "HIPDNN_TEST_ASYNC_CALLBACK_LOG_FILE";
    std::filesystem::path logFile = hipdnn_data_sdk::utilities::getEnv(PATH_ENV);
    std::optional<ScopedDirectory> directory;
    if(logFile.empty())
    {
        directory.emplace(claimScratchDirectory("async_callback_log"));
        logFile = directory->path() / "hipdnn.log";
    }

    const ScopedEnvironmentVariableSetter pathGuard(PATH_ENV, logFile.string());
    const ScopedEnvironmentVariableSetter logLevelGuard("HIPDNN_LOG_LEVEL", "info");
    const ScopedEnvironmentVariableSetter logFileGuard("HIPDNN_LOG_FILE", logFile.string());

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch-default"
    EXPECT_EXIT(logFromAsyncCallbackToFile(),
                testing::ExitedWithCode(0),
                "Recursive logging detected.*\\[info\\]");
#pragma clang diagnostic pop

    std::ifstream in(logFile);
    ASSERT_TRUE(in.is_open()) << "Log file was not created: " << logFile;
    std::ostringstream contents;
    contents << in.rdbuf();
    const std::string text = contents.str();
    EXPECT_THAT(text, ::testing::HasSubstr("outer message"));
    EXPECT_THAT(text, ::testing::Not(::testing::HasSubstr("hipdnnGetErrorString")));
}

// Test: Multiple callbacks (2 async + 2 sync) all receive logs independently
TEST_F(IntegrationBackendUserLoggingApis, MultipleCallbacksAllReceiveLogs)
{
    SKIP_IF_NO_DEVICES();

    // Helper struct for callbacks that need condition variable notification
    struct CounterWithNotify
    {
        std::atomic<int> count{0};
        std::mutex mtx;
        std::condition_variable cv;
    };

    const auto countingCallback
        = [](hipdnnUserLogCallbackHandle_t userHandle, hipdnnSeverity_t, const char*) {
              auto* c = static_cast<CounterWithNotify*>(userHandle);
              c->count.fetch_add(1);
              c->cv.notify_all();
          };

    CounterWithNotify asyncCount1;
    CounterWithNotify asyncCount2;
    CounterWithNotify syncCount1;
    CounterWithNotify syncCount2;

    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    // Register 4 callbacks: 2 async, 2 sync
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &asyncCount1),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &asyncCount2),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &syncCount1),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &syncCount2),
              HIPDNN_STATUS_SUCCESS);

    // Trigger logging
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);

    // Wait for async callbacks to deliver logs
    {
        std::unique_lock<std::mutex> lock(asyncCount1.mtx);
        asyncCount1.cv.wait_for(
            lock, ASYNC_LOG_TIMEOUT, [&] { return asyncCount1.count.load() > 0; });
    }
    {
        std::unique_lock<std::mutex> lock(asyncCount2.mtx);
        asyncCount2.cv.wait_for(
            lock, ASYNC_LOG_TIMEOUT, [&] { return asyncCount2.count.load() > 0; });
    }

    // All 4 callbacks should have received logs
    EXPECT_GT(asyncCount1.count.load(), 0) << "First async callback should receive logs";
    EXPECT_GT(asyncCount2.count.load(), 0) << "Second async callback should receive logs";
    EXPECT_GT(syncCount1.count.load(), 0) << "First sync callback should receive logs";
    EXPECT_GT(syncCount2.count.load(), 0) << "Second sync callback should receive logs";

    // Unregister all 4
    hipdnnSetUserLogCallback_ext(
        countingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, &asyncCount1);
    hipdnnSetUserLogCallback_ext(
        countingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, &asyncCount2);
    hipdnnSetUserLogCallback_ext(
        countingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, &syncCount1);
    hipdnnSetUserLogCallback_ext(
        countingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, &syncCount2);

    // Capture counts after unregistering
    const int async1After = asyncCount1.count.load();
    const int async2After = asyncCount2.count.load();
    const int sync1After = syncCount1.count.load();
    const int sync2After = syncCount2.count.load();

    // Trigger more logging — none of the callbacks should be invoked
    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    // Wait briefly to confirm no new callbacks arrive (expected to timeout)
    {
        std::unique_lock<std::mutex> lock(asyncCount1.mtx);
        asyncCount1.cv.wait_for(
            lock, NEGATIVE_ASSERT_TIMEOUT, [&] { return asyncCount1.count.load() > async1After; });
    }

    EXPECT_EQ(asyncCount1.count.load(), async1After)
        << "First async callback should not receive logs after unregister";
    EXPECT_EQ(asyncCount2.count.load(), async2After)
        << "Second async callback should not receive logs after unregister";
    EXPECT_EQ(syncCount1.count.load(), sync1After)
        << "First sync callback should not receive logs after unregister";
    EXPECT_EQ(syncCount2.count.load(), sync2After)
        << "Second sync callback should not receive logs after unregister";
}
