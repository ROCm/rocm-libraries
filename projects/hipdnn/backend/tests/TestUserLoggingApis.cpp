// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "LastErrorTestUtils.hpp"
#include "hipdnn_backend.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <logging/Logging.hpp>
#include <map>
#include <mutex>
#include <regex>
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

namespace
{
// Counts occurrences of tagged messages ("<prefix><tag>") delivered to a user callback.
struct TaggedMessageRecorder
{
    explicit TaggedMessageRecorder(std::string tagPrefix)
        : prefix(std::move(tagPrefix))
    {
    }

    std::string prefix;
    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, int> counts;

    static void callback(hipdnnUserLogCallbackHandle_t userHandle,
                         hipdnnSeverity_t /*severity*/,
                         const char* message)
    {
        auto* self = static_cast<TaggedMessageRecorder*>(userHandle);
        const std::string text(message);
        const size_t pos = text.find(self->prefix);
        if(pos == std::string::npos)
        {
            return;
        }
        std::string tag = text.substr(pos + self->prefix.size());
        while(!tag.empty() && (tag.back() == '\n' || tag.back() == '\r' || tag.back() == ' '))
        {
            tag.pop_back();
        }
        {
            const std::lock_guard<std::mutex> lock(self->mutex);
            ++self->counts[tag];
        }
        self->cv.notify_all();
    }

    int countOf(const std::string& tag)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto it = counts.find(tag);
        return it == counts.end() ? 0 : it->second;
    }

    bool waitForTag(const std::string& tag, std::chrono::seconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&] {
            const auto it = counts.find(tag);
            return it != counts.end() && it->second > 0;
        });
    }
};

// Unregisters a user callback on scope exit.
class ScopedUserCallback
{
public:
    ScopedUserCallback(hipdnnUserLogCallback_t callback, hipdnnUserLogCallbackHandle_t handle)
        : _callback(callback)
        , _handle(handle)
    {
    }

    ~ScopedUserCallback()
    {
        hipdnnSetUserLogCallback_ext(_callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_ASYNC, _handle);
    }

    ScopedUserCallback(const ScopedUserCallback&) = delete;
    ScopedUserCallback& operator=(const ScopedUserCallback&) = delete;
    ScopedUserCallback(ScopedUserCallback&&) = delete;
    ScopedUserCallback& operator=(ScopedUserCallback&&) = delete;

private:
    hipdnnUserLogCallback_t _callback;
    hipdnnUserLogCallbackHandle_t _handle;
};

// Logs a sentinel and waits for the single async worker thread to deliver it, proving all
// messages enqueued before this call have been processed.
void drainAsyncQueue()
{
    TaggedMessageRecorder sentinel{"[drain_sentinel]:"};
    const ScopedUserCallback sentinelGuard(&TaggedMessageRecorder::callback, &sentinel);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(&TaggedMessageRecorder::callback,
                                           HIPDNN_SEV_INFO,
                                           HIPDNN_LOG_CALLBACK_ASYNC,
                                           &sentinel),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[drain_sentinel]:done");
    ASSERT_TRUE(sentinel.waitForTag("done", ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for async queue to drain";
}
} // namespace

// Test: Switching SYNC -> ASYNC while earlier messages are still queued delivers each message
// once (no duplicates from the backlog).
TEST_F(IntegrationBackendUserLoggingApis, SyncToAsyncWithBacklogDeliversEachMessageOnce)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    TaggedMessageRecorder recorder{"[sync_to_async]:"};
    const ScopedUserCallback guard(&TaggedMessageRecorder::callback, &recorder);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &TaggedMessageRecorder::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &recorder),
        HIPDNN_STATUS_SUCCESS);

    constexpr int COUNT = 10;
    for(int i = 0; i < COUNT; ++i)
    {
        const std::string msg = "[sync_to_async]:before_" + std::to_string(i);
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
        EXPECT_EQ(recorder.countOf("before_" + std::to_string(i)), 1);
    }

    // Switch SYNC -> ASYNC while all "before_*" messages are still sitting in the async queue.
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(&TaggedMessageRecorder::callback,
                                           HIPDNN_SEV_INFO,
                                           HIPDNN_LOG_CALLBACK_ASYNC,
                                           &recorder),
              HIPDNN_STATUS_SUCCESS);

    for(int i = 0; i < COUNT; ++i)
    {
        const std::string msg = "[sync_to_async]:after_" + std::to_string(i);
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
    }

    blocker.release();
    drainAsyncQueue();

    for(int i = 0; i < COUNT; ++i)
    {
        EXPECT_EQ(recorder.countOf("before_" + std::to_string(i)), 1) << "index " << i;
        EXPECT_EQ(recorder.countOf("after_" + std::to_string(i)), 1) << "index " << i;
    }
}

// Test: Switching ASYNC -> SYNC while earlier messages are still queued delivers each message
// once (no queued messages lost).
TEST_F(IntegrationBackendUserLoggingApis, AsyncToSyncWithBacklogDeliversEachMessageOnce)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    TaggedMessageRecorder recorder{"[async_to_sync]:"};
    const ScopedUserCallback guard(&TaggedMessageRecorder::callback, &recorder);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(&TaggedMessageRecorder::callback,
                                           HIPDNN_SEV_INFO,
                                           HIPDNN_LOG_CALLBACK_ASYNC,
                                           &recorder),
              HIPDNN_STATUS_SUCCESS);

    constexpr int COUNT = 10;
    for(int i = 0; i < COUNT; ++i)
    {
        const std::string msg = "[async_to_sync]:before_" + std::to_string(i);
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
    }

    // Switch ASYNC -> SYNC while all "before_*" messages are still sitting in the async queue.
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &TaggedMessageRecorder::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &recorder),
        HIPDNN_STATUS_SUCCESS);

    for(int i = 0; i < COUNT; ++i)
    {
        const std::string msg = "[async_to_sync]:after_" + std::to_string(i);
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
        EXPECT_EQ(recorder.countOf("after_" + std::to_string(i)), 1);
    }

    blocker.release();
    drainAsyncQueue();

    for(int i = 0; i < COUNT; ++i)
    {
        EXPECT_EQ(recorder.countOf("before_" + std::to_string(i)), 1) << "index " << i;
        EXPECT_EQ(recorder.countOf("after_" + std::to_string(i)), 1) << "index " << i;
    }
}

// Test: Repeated ASYNC <-> SYNC toggles with a parked worker deliver every message once.
TEST_F(IntegrationBackendUserLoggingApis, RepeatedModeSwitchesWithBacklogDeliverEachMessageOnce)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    TaggedMessageRecorder recorder{"[multi_switch]:"};
    const ScopedUserCallback guard(&TaggedMessageRecorder::callback, &recorder);

    constexpr int PER_PHASE = 5;
    const std::array<hipdnnLogCallbackMode_t, 4> phases = {
        HIPDNN_LOG_CALLBACK_ASYNC,
        HIPDNN_LOG_CALLBACK_SYNC,
        HIPDNN_LOG_CALLBACK_ASYNC,
        HIPDNN_LOG_CALLBACK_SYNC,
    };

    for(size_t phase = 0; phase < phases.size(); ++phase)
    {
        ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                      &TaggedMessageRecorder::callback, HIPDNN_SEV_INFO, phases[phase], &recorder),
                  HIPDNN_STATUS_SUCCESS);
        for(int i = 0; i < PER_PHASE; ++i)
        {
            const std::string msg
                = "[multi_switch]:p" + std::to_string(phase) + "_" + std::to_string(i);
            hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
        }
    }

    blocker.release();
    drainAsyncQueue();

    for(size_t phase = 0; phase < phases.size(); ++phase)
    {
        for(int i = 0; i < PER_PHASE; ++i)
        {
            const std::string tag = "p" + std::to_string(phase) + "_" + std::to_string(i);
            EXPECT_EQ(recorder.countOf(tag), 1) << tag;
        }
    }
}

// Test: Switching SYNC -> ASYNC from inside the SYNC callback does not deadlock and delivers
// every message once, including when the triggering message is still queued asynchronously.
TEST_F(IntegrationBackendUserLoggingApis, ModeSwitchFromInsideSyncCallback)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    struct SelfSwitchingSyncState
    {
        TaggedMessageRecorder recorder{"[sync_self_switch]:"};
        std::atomic<bool> switched{false};
        std::atomic<hipdnnStatus_t> switchStatus{HIPDNN_STATUS_INTERNAL_ERROR};

        static void callback(hipdnnUserLogCallbackHandle_t userHandle,
                             hipdnnSeverity_t severity,
                             const char* message)
        {
            auto* self = static_cast<SelfSwitchingSyncState*>(userHandle);
            TaggedMessageRecorder::callback(&self->recorder, severity, message);
            if(!self->switched.exchange(true))
            {
                self->switchStatus.store(hipdnnSetUserLogCallback_ext(
                    &callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, self));
            }
        }
    } state;

    const ScopedUserCallback guard(&SelfSwitchingSyncState::callback, &state);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &SelfSwitchingSyncState::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &state),
        HIPDNN_STATUS_SUCCESS);

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[sync_self_switch]:trigger");
    EXPECT_TRUE(state.switched.load());
    EXPECT_EQ(state.switchStatus.load(), HIPDNN_STATUS_SUCCESS);

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[sync_self_switch]:after_0");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[sync_self_switch]:after_1");

    blocker.release();
    drainAsyncQueue();

    EXPECT_EQ(state.recorder.countOf("trigger"), 1);
    EXPECT_EQ(state.recorder.countOf("after_0"), 1);
    EXPECT_EQ(state.recorder.countOf("after_1"), 1);
}

// Test: Switching ASYNC -> SYNC from inside the ASYNC callback does not deadlock and delivers
// every queued and subsequent message once.
TEST_F(IntegrationBackendUserLoggingApis, ModeSwitchFromInsideAsyncCallback)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    WorkerBlocker blocker;
    const WorkerBlockerGuard blockerGuard(blocker);
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  &WorkerBlocker::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &blocker),
              HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "park the worker");
    ASSERT_TRUE(blocker.waitUntilEntered(ASYNC_LOG_TIMEOUT));

    struct SelfSwitchingAsyncState
    {
        TaggedMessageRecorder recorder{"[async_self_switch]:"};
        std::mutex switchMutex;
        std::condition_variable switchCv;
        bool switched = false;
        std::atomic<hipdnnStatus_t> switchStatus{HIPDNN_STATUS_INTERNAL_ERROR};

        static void callback(hipdnnUserLogCallbackHandle_t userHandle,
                             hipdnnSeverity_t severity,
                             const char* message)
        {
            auto* self = static_cast<SelfSwitchingAsyncState*>(userHandle);
            TaggedMessageRecorder::callback(&self->recorder, severity, message);

            bool shouldSwitch = false;
            {
                const std::lock_guard<std::mutex> lock(self->switchMutex);
                if(!self->switched)
                {
                    shouldSwitch = true;
                }
            }
            if(shouldSwitch)
            {
                const auto status = hipdnnSetUserLogCallback_ext(
                    &callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, self);
                self->switchStatus.store(status);
                {
                    const std::lock_guard<std::mutex> lock(self->switchMutex);
                    self->switched = true;
                }
                self->switchCv.notify_all();
            }
        }

        bool waitUntilSwitched(std::chrono::seconds timeout)
        {
            std::unique_lock<std::mutex> lock(switchMutex);
            return switchCv.wait_for(lock, timeout, [&] { return switched; });
        }
    } state;

    const ScopedUserCallback guard(&SelfSwitchingAsyncState::callback, &state);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &SelfSwitchingAsyncState::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &state),
        HIPDNN_STATUS_SUCCESS);

    // Queue the triggering message plus two more behind it before unblocking the worker.
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[async_self_switch]:trigger");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[async_self_switch]:queued_0");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[async_self_switch]:queued_1");

    blocker.release();
    ASSERT_TRUE(state.waitUntilSwitched(ASYNC_LOG_TIMEOUT))
        << "Timed out waiting for async callback to switch itself to SYNC";
    EXPECT_EQ(state.switchStatus.load(), HIPDNN_STATUS_SUCCESS);

    // Log messages after the callback switched itself to SYNC.
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[async_self_switch]:after_0");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "[async_self_switch]:after_1");

    drainAsyncQueue();

    EXPECT_EQ(state.recorder.countOf("trigger"), 1);
    EXPECT_EQ(state.recorder.countOf("queued_0"), 1);
    EXPECT_EQ(state.recorder.countOf("queued_1"), 1);
    EXPECT_EQ(state.recorder.countOf("after_0"), 1);
    EXPECT_EQ(state.recorder.countOf("after_1"), 1);
}

// Test: Concurrent logging from multiple threads while rapidly toggling SYNC <-> ASYNC delivers
// every message exactly once.
TEST_F(IntegrationBackendUserLoggingApis,
       ConcurrentLoggingDuringModeSwitchesDeliversEachMessageOnce)
{
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);

    TaggedMessageRecorder recorder{"[concurrent_switch]:"};
    const ScopedUserCallback guard(&TaggedMessageRecorder::callback, &recorder);
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(
            &TaggedMessageRecorder::callback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &recorder),
        HIPDNN_STATUS_SUCCESS);

    constexpr int NUM_PRODUCERS = 4;
    constexpr int MESSAGES_PER_PRODUCER = 100;
    std::atomic<bool> producersDone{false};

    std::thread switcher([&]() {
        bool toAsync = true;
        while(!producersDone.load(std::memory_order_acquire))
        {
            const auto mode = toAsync ? HIPDNN_LOG_CALLBACK_ASYNC : HIPDNN_LOG_CALLBACK_SYNC;
            EXPECT_EQ(hipdnnSetUserLogCallback_ext(
                          &TaggedMessageRecorder::callback, HIPDNN_SEV_INFO, mode, &recorder),
                      HIPDNN_STATUS_SUCCESS);
            toAsync = !toAsync;
            std::this_thread::yield();
        }
    });

    std::vector<std::thread> producers;
    producers.reserve(NUM_PRODUCERS);
    for(int tid = 0; tid < NUM_PRODUCERS; ++tid)
    {
        producers.emplace_back([tid]() {
            for(int seq = 0; seq < MESSAGES_PER_PRODUCER; ++seq)
            {
                const std::string msg
                    = "[concurrent_switch]:t" + std::to_string(tid) + "_" + std::to_string(seq);
                hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, msg.c_str());
            }
        });
    }

    for(auto& producer : producers)
    {
        producer.join();
    }
    producersDone.store(true, std::memory_order_release);
    switcher.join();

    drainAsyncQueue();

    for(int tid = 0; tid < NUM_PRODUCERS; ++tid)
    {
        for(int seq = 0; seq < MESSAGES_PER_PRODUCER; ++seq)
        {
            const std::string tag = "t" + std::to_string(tid) + "_" + std::to_string(seq);
            EXPECT_EQ(recorder.countOf(tag), 1) << tag;
        }
    }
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
