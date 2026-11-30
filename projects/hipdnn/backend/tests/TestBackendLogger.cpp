// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "hipdnn_backend.h"
#include "gtest/internal/gtest-port.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <iostream>
#include <mutex>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <logging/Logging.hpp>

namespace
{

/// Whole content of @p path, or an empty string when it does not exist. Reading is enough to
/// tell "not written yet" from "written": these tests never wait for a file to appear.
std::string readLogFile(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    if(!stream.is_open())
    {
        return {};
    }
    return {(std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>()};
}

/// Number of complete records in @p content carrying @p marker: a record counts only once its
/// terminating newline is in the file, so a partially flushed line is not mistaken for one.
size_t countCompleteRecords(const std::string& content, const std::string& marker)
{
    const std::string terminated = marker + "\n";
    size_t count = 0;
    for(size_t pos = content.find(terminated); pos != std::string::npos;
        pos = content.find(terminated, pos + terminated.size()))
    {
        ++count;
    }
    return count;
}

} // namespace

class TestBackendLogger : public ::testing::Test
{
protected:
    std::string _logFile;
    std::array<int, 2> _stderrPipe;
    int _oldStderr;
    std::unique_ptr<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> _logLevelGuard;
    std::unique_ptr<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> _logFileGuard;
    bool _stderrContentRetrieved = false;

public:
    void SetUp() override
    {
        _logLevelGuard
            = std::make_unique<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter>(
                "HIPDNN_LOG_LEVEL");
        _logFileGuard
            = std::make_unique<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter>(
                "HIPDNN_LOG_FILE");

        hipdnn_backend::logging::loggerShutdown();

        testing::internal::CaptureStderr();

        hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "off");
        hipdnn_data_sdk::utilities::unsetEnv("HIPDNN_LOG_FILE");
    }

    void TearDown() override
    {
        hipdnn_backend::logging::loggerShutdown();

        _logLevelGuard.reset();
        _logFileGuard.reset();

        if(!_logFile.empty())
        {
            std::remove(_logFile.c_str());
        }
    }

    std::string getStderrContent()
    {
        EXPECT_FALSE(_stderrContentRetrieved)
            << "getStderrContent() can only be called once per test";
        if(_stderrContentRetrieved)
        {
            return {};
        }
        _stderrContentRetrieved = true;

        hipdnn_backend::logging::loggerShutdown();

        return testing::internal::GetCapturedStderr();
    }
};

TEST_F(TestBackendLogger, MacrosDontLogWhenOff)
{
    HIPDNN_BACKEND_LOG_INFO("Initializing with info message");
    HIPDNN_BACKEND_LOG_WARN("Initializing with warn message");
    HIPDNN_BACKEND_LOG_ERROR("Initializing with error message");
    HIPDNN_BACKEND_LOG_FATAL("Initializing with fatal message");

    const std::string logContent = getStderrContent();
    EXPECT_TRUE(logContent.empty())
        << std::string("Expected stderr to be empty, but it contained:\n") << logContent;
}

TEST_F(TestBackendLogger, SetLogLevelOverridesEnvironmentVariable)
{
    // Environment variable says "off", but we'll programmatically set to "info"
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "off");

    // Programmatically set log level to WARN (before any logging)
    hipdnn_data_sdk::logging::setLogLevel(HIPDNN_SEV_WARN);

    // Log messages at various levels
    HIPDNN_BACKEND_LOG_INFO("Info message should not appear");
    HIPDNN_BACKEND_LOG_WARN("Warn message should appear");
    HIPDNN_BACKEND_LOG_ERROR("Error message should appear");

    const std::string logContent = getStderrContent();

    // All messages should appear because we set log level to INFO programmatically
    EXPECT_EQ(logContent.find("Info message should not appear"), std::string::npos)
        << "Expected info message in stderr, actual content:\n"
        << logContent;
    EXPECT_NE(logContent.find("Warn message should appear"), std::string::npos)
        << "Expected warn message in stderr, actual content:\n"
        << logContent;
    EXPECT_NE(logContent.find("Error message should appear"), std::string::npos)
        << "Expected error message in stderr, actual content:\n"
        << logContent;
}

TEST_F(TestBackendLogger, MacrosRespectLogLevelInfo)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    HIPDNN_BACKEND_LOG_INFO("Info test message");
    HIPDNN_BACKEND_LOG_WARN("Warn test message");
    HIPDNN_BACKEND_LOG_ERROR("Error test message");
    HIPDNN_BACKEND_LOG_FATAL("Fatal test message");

    const std::string logContent = getStderrContent();
    EXPECT_NE(logContent.find("Info test message"), std::string::npos);
    EXPECT_NE(logContent.find("Warn test message"), std::string::npos);
    EXPECT_NE(logContent.find("Error test message"), std::string::npos);
    EXPECT_NE(logContent.find("Fatal test message"), std::string::npos);
}

TEST_F(TestBackendLogger, MacrosRespectLogLevelWarn)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "warn");

    HIPDNN_BACKEND_LOG_INFO("Info should not appear");
    HIPDNN_BACKEND_LOG_WARN("Warn should appear");
    HIPDNN_BACKEND_LOG_ERROR("Error should appear");
    HIPDNN_BACKEND_LOG_FATAL("Fatal should appear");

    const std::string logContent = getStderrContent();
    EXPECT_EQ(logContent.find("Info should not appear"), std::string::npos);
    EXPECT_NE(logContent.find("Warn should appear"), std::string::npos);
    EXPECT_NE(logContent.find("Error should appear"), std::string::npos);
    EXPECT_NE(logContent.find("Fatal should appear"), std::string::npos);
}

TEST_F(TestBackendLogger, MacrosRespectLogLevelError)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "error");

    HIPDNN_BACKEND_LOG_INFO("Info should not appear");
    HIPDNN_BACKEND_LOG_WARN("Warn should not appear");
    HIPDNN_BACKEND_LOG_ERROR("Error should appear");
    HIPDNN_BACKEND_LOG_ERROR("Fatal should appear");

    const std::string logContent = getStderrContent();
    EXPECT_EQ(logContent.find("Info should not appear"), std::string::npos);
    EXPECT_EQ(logContent.find("Warn should not appear"), std::string::npos);
    EXPECT_NE(logContent.find("Error should appear"), std::string::npos);
    EXPECT_NE(logContent.find("Fatal should appear"), std::string::npos);
}

TEST_F(TestBackendLogger, LoggingCanBeReinitialized)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");
    HIPDNN_BACKEND_LOG_INFO("This first info log should appear");

    hipdnn_backend::logging::loggerShutdown();

    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "off");
    HIPDNN_BACKEND_LOG_INFO("This should not appear");

    hipdnn_backend::logging::loggerShutdown();

    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");
    HIPDNN_BACKEND_LOG_INFO("This second info log should appear after reinitialization");

    const std::string logContent = getStderrContent();
    EXPECT_NE(logContent.find("This first info log should appear"), std::string::npos)
        << "Expected to find: \"This first info log should appear\" in stderr."
        << "\nActual stderr content:\n"
        << logContent;
    EXPECT_EQ(logContent.find("This should not appear"), std::string::npos)
        << "Expected NOT to find: \"This should not appear\" in stderr."
        << "\nActual stderr content:\n"
        << logContent;
    EXPECT_NE(logContent.find("This second info log should appear after reinitialization"),
              std::string::npos)
        << "Expected to find: \"This second info log should appear after reinitialization\" in "
           "stderr."
        << "\nActual stderr content:\n"
        << logContent;
}

TEST_F(TestBackendLogger, LogPatternFormatIsCorrectOnStderr)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    HIPDNN_BACKEND_LOG_INFO("Pattern format test message");

    const std::string logContent = getStderrContent();

    // [timestamp format] [thread id] [log level] [hipdnn_backend] message
    const std::regex patternRegex(
        R"(\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}\] \[tid \d+\] \[info\] \[hipdnn_backend\] Pattern format test message)");

    EXPECT_TRUE(std::regex_search(logContent, patternRegex))
        << std::string("Expected log format pattern not found. Stderr content:\n") << logContent;
}

TEST_F(TestBackendLogger, MultipleMessagesAreLoggedToStderr)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    HIPDNN_BACKEND_LOG_INFO("First backend message");
    HIPDNN_BACKEND_LOG_INFO("Second backend message");
    HIPDNN_BACKEND_LOG_INFO("Third backend message");

    const std::string logContent = getStderrContent();
    EXPECT_NE(logContent.find("First backend message"), std::string::npos);
    EXPECT_NE(logContent.find("Second backend message"), std::string::npos);
    EXPECT_NE(logContent.find("Third backend message"), std::string::npos);

    // Verify expected order
    const size_t pos1 = logContent.find("First backend message");
    const size_t pos2 = logContent.find("Second backend message");
    const size_t pos3 = logContent.find("Third backend message");

    EXPECT_TRUE(pos1 < pos2 && pos2 < pos3)
        << std::string("Messages not logged in expected order to stderr");
}

TEST_F(TestBackendLogger, LogFileCanBeSpecifiedByEnvVar)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
    _logFile = (scratch.path() / "custom.log").string();
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", _logFile.c_str());
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    const std::string marker = "Logging to custom file";
    HIPDNN_BACKEND_LOG_INFO("{}", marker);

    // Read before any shutdown: the record is in the file when the logging call returns.
    const std::string logFileContent = readLogFile(_logFile);
    EXPECT_EQ(countCompleteRecords(logFileContent, marker), 1U)
        << "Expected exactly one complete record carrying \"" << marker << "\" in " << _logFile
        << " before shutdown.\nActual log content:\n"
        << logFileContent;

    const auto stdErrContent = getStderrContent();

    const std::string afterShutdown = readLogFile(_logFile);
    EXPECT_EQ(countCompleteRecords(afterShutdown, marker), 1U)
        << "Shutdown changed the record count in " << _logFile << ".\nActual log content:\n"
        << afterShutdown;

    EXPECT_EQ(stdErrContent.find(marker), std::string::npos)
        << "Expected NOT to find: \"" << marker << "\" in stderr." << "\nActual stderr content:\n"
        << stdErrContent;
}

TEST_F(TestBackendLogger, ParamsAreNotExpandedIfLogLevelIsDisabled)
{
    bool wasCalledForInfo = false;
    bool wasCalledForWarn = false;
    bool wasCalledForError = false;
    bool wasCalledForFatal = false;
    const std::string infoMessage("info log message");
    const std::string warnMessage("warn log message");
    const std::string errorMessage("error log message");
    const std::string fatalMessage("fatal log message");
    auto trackingLambda = [](bool& wasCalled, std::string message) {
        wasCalled = true;
        return message;
    };

    // Set level to error so info and warn should be ignored
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "error");

    HIPDNN_BACKEND_LOG_INFO(trackingLambda(wasCalledForInfo, infoMessage));
    HIPDNN_BACKEND_LOG_WARN(trackingLambda(wasCalledForWarn, warnMessage));
    HIPDNN_BACKEND_LOG_ERROR(trackingLambda(wasCalledForError, errorMessage));
    HIPDNN_BACKEND_LOG_FATAL(trackingLambda(wasCalledForFatal, fatalMessage));

    const std::string logContent = getStderrContent();

    EXPECT_THAT(logContent, ::testing::Not(::testing::HasSubstr(infoMessage)));
    EXPECT_THAT(logContent, ::testing::Not(::testing::HasSubstr(infoMessage)));
    EXPECT_THAT(logContent, ::testing::Not(::testing::HasSubstr(warnMessage)));
    EXPECT_THAT(logContent, ::testing::Not(::testing::HasSubstr(warnMessage)));
    EXPECT_THAT(logContent, ::testing::HasSubstr(errorMessage));
    EXPECT_THAT(logContent, ::testing::HasSubstr(fatalMessage));
    EXPECT_FALSE(wasCalledForInfo);
    EXPECT_FALSE(wasCalledForWarn);
    EXPECT_TRUE(wasCalledForError);
    EXPECT_TRUE(wasCalledForFatal);
}

TEST_F(TestBackendLogger, ShutdownThenReinitializeConcurrently)
{
    _logFile = "concurrent_logging_test.log";
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", _logFile.c_str());
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    constexpr int NUM_LOGGER_THREADS = 8;
    constexpr int NUM_SHUTDOWN_THREADS = 2;
    constexpr int SHUTDOWN_ITERATIONS = 30;

    std::atomic<bool> startFlag{false};
    std::atomic<bool> stopFlag{false};
    std::vector<std::thread> threads;
    threads.reserve(NUM_LOGGER_THREADS + NUM_SHUTDOWN_THREADS);

    // Threads that continuously log (triggering lazy init if shutdown occurred)
    for(int i = 0; i < NUM_LOGGER_THREADS; ++i)
    {
        threads.emplace_back([&, threadId = i]() {
            while(!startFlag.load())
            {
                std::this_thread::yield();
            }

            int msgCount = 0;
            while(!stopFlag.load())
            {
                HIPDNN_BACKEND_LOG_INFO("Logger thread {} message {}", threadId, msgCount++);
                // Small yield to allow interleaving
                if(msgCount % 10 == 0)
                {
                    std::this_thread::yield();
                }
            }
        });
    }

    // Threads that periodically call shutdown
    for(int i = 0; i < NUM_SHUTDOWN_THREADS; ++i)
    {
        threads.emplace_back([&]() {
            while(!startFlag.load())
            {
                std::this_thread::yield();
            }

            for(int j = 0; j < SHUTDOWN_ITERATIONS && !stopFlag.load(); ++j)
            {
                hipdnn_backend::logging::loggerShutdown();
                // Small delay between shutdowns
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        });
    }

    // Start all threads simultaneously
    startFlag.store(true);

    // Let them race for a bit
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    // Signal stop
    stopFlag.store(true);

    // Join all threads
    for(auto& t : threads)
    {
        t.join();
    }

    // Consume captured stderr to clean up for the fixture
    testing::internal::GetCapturedStderr();

    // If we get here without crashing or deadlocking, the test passes
}

TEST_F(TestBackendLogger, ConcurrentLoggingToFile)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
    _logFile = (scratch.path() / "concurrent.log").string();
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", _logFile.c_str());
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    constexpr int NUM_THREADS = 4;
    constexpr int LOGS_PER_THREAD = 100;
    std::atomic<bool> startFlag{false};
    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);

    // Create logging threads
    for(int i = 0; i < NUM_THREADS; ++i)
    {
        threads.emplace_back([&, threadId = i]() {
            // Wait for start signal
            while(!startFlag.load())
            {
                std::this_thread::yield();
            }

            for(int j = 0; j < LOGS_PER_THREAD; ++j)
            {
                HIPDNN_BACKEND_LOG_INFO("Thread {} message {}", threadId, j);
            }
        });
    }

    // Start all threads simultaneously
    startFlag.store(true);

    // Join all threads
    for(auto& t : threads)
    {
        t.join();
    }

    // Read before any shutdown: every record of a returned logging call is already in the
    // file. Producers are unordered with respect to each other; only completeness is checked.
    const std::string logContent = readLogFile(_logFile);
    EXPECT_FALSE(logContent.empty()) << "Log file was not created or is empty: " << _logFile;

    for(int threadId = 0; threadId < NUM_THREADS; ++threadId)
    {
        for(int j = 0; j < LOGS_PER_THREAD; ++j)
        {
            const std::string expectedMarker
                = "Thread " + std::to_string(threadId) + " message " + std::to_string(j);
            EXPECT_EQ(countCompleteRecords(logContent, expectedMarker), 1U)
                << "Expected exactly one complete record \"" << expectedMarker << "\" in "
                << _logFile << " before shutdown";
        }
    }

    // Close the log file before removing the scratch directory, then release stderr capture.
    static_cast<void>(getStderrContent());
}

namespace
{

constexpr auto K_CALL_DEADLINE = std::chrono::seconds(10);

// Runs body on a worker thread with a deadline. A worker that misses the deadline can be
// neither joined nor cancelled, so the test reports the failure and ends the process. The
// fixture captures stderr, so the report goes to stdout.
void runWithDeadline(const char* description, const std::function<void()>& body)
{
    auto worker = std::async(std::launch::async, body);
    if(worker.wait_for(K_CALL_DEADLINE) == std::future_status::timeout)
    {
        std::fprintf(stdout,
                     "FAILED: %s did not return within %lld s\n",
                     description,
                     static_cast<long long>(K_CALL_DEADLINE.count()));
        std::fflush(nullptr);
        std::_Exit(EXIT_FAILURE);
    }
    worker.get();
}

// Two HIPDNN_LOG_FILE values that cannot be opened: a file whose parent directory is missing
// and cannot be created (a regular file occupies its path), and an existing directory.
class UnopenableLogFilePaths
{
public:
    UnopenableLogFilePaths()
        : _root(std::filesystem::temp_directory_path()
                / ("hipdnn_unopenable_log_"
                   + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
    {
        std::filesystem::create_directories(_root / "existing_directory");
        std::ofstream(_root / "regular_file") << "not a directory";
    }

    ~UnopenableLogFilePaths()
    {
        std::error_code ec;
        std::filesystem::remove_all(_root, ec);
    }

    UnopenableLogFilePaths(const UnopenableLogFilePaths&) = delete;
    UnopenableLogFilePaths& operator=(const UnopenableLogFilePaths&) = delete;
    UnopenableLogFilePaths(UnopenableLogFilePaths&&) = delete;
    UnopenableLogFilePaths& operator=(UnopenableLogFilePaths&&) = delete;

    std::vector<std::string> all() const
    {
        return {(_root / "regular_file" / "missing_directory" / "hipdnn.log").string(),
                (_root / "existing_directory").string()};
    }

private:
    std::filesystem::path _root;
};

struct SelfRemovalState
{
    std::atomic<int> invocations{0};
    std::atomic<hipdnnStatus_t> removalStatus{HIPDNN_STATUS_INTERNAL_ERROR};
};

// Unregisters itself from its first message.
void selfRemovingCallback(hipdnnUserLogCallbackHandle_t userHandle,
                          hipdnnSeverity_t /*severity*/,
                          const char* /*message*/)
{
    auto* state = static_cast<SelfRemovalState*>(userHandle);
    if(state->invocations.fetch_add(1) == 0)
    {
        state->removalStatus.store(hipdnn_backend::logging::setUserLogCallback(
            selfRemovingCallback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, userHandle));
    }
}

struct CallbackCounter
{
    std::atomic<int> invocations{0};
};

void countingCallback(hipdnnUserLogCallbackHandle_t userHandle,
                      hipdnnSeverity_t /*severity*/,
                      const char* /*message*/)
{
    static_cast<CallbackCounter*>(userHandle)->invocations.fetch_add(1);
}

struct AddingCallbackState
{
    std::atomic<int> invocations{0};
    std::atomic<hipdnnStatus_t> addStatus{HIPDNN_STATUS_INTERNAL_ERROR};
    CallbackCounter added;
};

// Registers countingCallback (with &state->added) from its first message.
void addingCallback(hipdnnUserLogCallbackHandle_t userHandle,
                    hipdnnSeverity_t /*severity*/,
                    const char* /*message*/)
{
    auto* state = static_cast<AddingCallbackState*>(userHandle);
    if(state->invocations.fetch_add(1) == 0)
    {
        state->addStatus.store(hipdnn_backend::logging::setUserLogCallback(
            countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &state->added));
    }
}

// Runs as the statement of a threadsafe death test, in a fresh process, so the backend
// library's own logger is initialized here by the first C API call, with these variables.
// The temporary paths are removed before exiting; any failed call is a nonzero exit status.
[[noreturn]] void createHandleWithUnopenableLogFile(size_t pathIndex)
{
    int status = 0;
    {
        const UnopenableLogFilePaths unopenable;
        hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");
        hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE",
                                           unopenable.all().at(pathIndex).c_str());

        // hipdnnCreate is only the logging trigger here. An empty absolute plugin search path
        // keeps provider plugins out of the unit binary.
        if(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE)
               != HIPDNN_STATUS_SUCCESS
           || hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE)
                  != HIPDNN_STATUS_SUCCESS)
        {
            status = 2;
        }

        hipdnnHandle_t handle = nullptr;
        if(hipdnnCreate(&handle) != HIPDNN_STATUS_SUCCESS || handle == nullptr)
        {
            status = 3;
        }
        else if(hipdnnDestroy(handle) != HIPDNN_STATUS_SUCCESS)
        {
            status = 4;
        }
    }
    std::exit(status);
}

} // namespace

// Port of the exploratory test Issue_A2_02_unopenable_log_file_terminates_process. An
// HIPDNN_LOG_FILE that cannot be opened neither terminates the process nor changes the API
// result: hipDNN warns on stderr, naming the variable, and logs to stderr instead.
// hipdnnCreate reaches the logger inside the backend library, which this binary cannot reset
// (TestBackendLogger resets the copy linked into the test binary), so each case runs in a
// fresh process where that logger starts uninitialized.
TEST(TestBackendLoggerFreshProcess, HandleCreationDoesNotTerminate)
{
    SKIP_IF_NO_DEVICES();

    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // EXPECT_EXIT expands to a switch over AssumeRole() carrying no default label. The
    // diagnostic is attributed to this expansion site rather than to the GoogleTest
    // header, so -isystem does not suppress it and -Werror makes it fatal.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch-default"
    // A file whose parent directory cannot be created
    EXPECT_EXIT(
        createHandleWithUnopenableLogFile(0), testing::ExitedWithCode(0), "HIPDNN_LOG_FILE");
    // A path that is an existing directory
    EXPECT_EXIT(
        createHandleWithUnopenableLogFile(1), testing::ExitedWithCode(0), "HIPDNN_LOG_FILE");
#pragma clang diagnostic pop
}

// Port of the exploratory test Issue_A2_02_unopenable_log_file_terminates_process, through
// backendLoggingCallback, the function hipdnnLoggingCallback_ext forwards frontend log calls to.
TEST_F(TestBackendLogger, FrontendLogCallDoesNotTerminate)
{
    const UnopenableLogFilePaths unopenable;
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    const auto paths = unopenable.all();
    for(size_t i = 0; i < paths.size(); ++i)
    {
        hipdnn_backend::logging::loggerShutdown();
        hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", paths[i].c_str());

        hipdnn_backend::logging::backendLoggingCallback(
            HIPDNN_SEV_INFO, ("Frontend message " + std::to_string(i)).c_str());
    }

    const std::string logContent = getStderrContent();
    EXPECT_THAT(logContent, ::testing::HasSubstr("HIPDNN_LOG_FILE"));
    for(size_t i = 0; i < paths.size(); ++i)
    {
        EXPECT_THAT(logContent, ::testing::HasSubstr(paths[i]));
        EXPECT_THAT(logContent, ::testing::HasSubstr("Frontend message " + std::to_string(i)));
    }
}

// Port of the exploratory test Issue_C4_03_level_raised_after_first_call_leaves_stderr_silent.
// Logging initialized while the level is OFF writes to stderr once the level is raised.
TEST_F(TestBackendLogger, StderrReceivesLogsAfterLevelRaised)
{
    HIPDNN_BACKEND_LOG_INFO("Logged while the level is off");

    EXPECT_EQ(hipdnn_backend::logging::setGlobalLogLevel(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    HIPDNN_BACKEND_LOG_INFO("Logged after the level was raised");

    const std::string logContent = getStderrContent();
    EXPECT_THAT(logContent, ::testing::Not(::testing::HasSubstr("Logged while the level is off")));
    EXPECT_THAT(logContent, ::testing::HasSubstr("Logged after the level was raised"));
}

// As StderrReceivesLogsAfterLevelRaised, with the level raised directly in the data SDK, so
// only the first enabled message can create the console sink.
TEST_F(TestBackendLogger, StderrReceivesLogsAfterSdkLevelRaised)
{
    HIPDNN_BACKEND_LOG_INFO("Logged while the level is off");

    hipdnn_data_sdk::logging::setLogLevel(HIPDNN_SEV_INFO);
    HIPDNN_BACKEND_LOG_INFO("Logged after the level was raised");

    const std::string logContent = getStderrContent();
    EXPECT_THAT(logContent, ::testing::HasSubstr("Logged after the level was raised"));
}

// As StderrReceivesLogsAfterLevelRaised, with HIPDNN_LOG_FILE set: no file exists while the
// level is OFF, and the file receives the logs once the level is raised.
TEST_F(TestBackendLogger, LogFileReceivesLogsAfterLevelRaised)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
    _logFile = (scratch.path() / "level-raised.log").string();
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", _logFile.c_str());

    HIPDNN_BACKEND_LOG_INFO("Logged while the level is off");
    EXPECT_FALSE(std::filesystem::exists(_logFile))
        << "A log file was created while the level is OFF: " << _logFile;

    EXPECT_EQ(hipdnn_backend::logging::setGlobalLogLevel(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    HIPDNN_BACKEND_LOG_INFO("Logged after the level was raised");

    // Read before any shutdown: the first record accepted after the level is raised is in
    // the file when its logging call returns.
    const std::string logFileContent = readLogFile(_logFile);
    EXPECT_EQ(countCompleteRecords(logFileContent, "Logged after the level was raised"), 1U)
        << "Expected the raised-level record in " << _logFile
        << " before shutdown.\nActual log content:\n"
        << logFileContent;
    EXPECT_EQ(countCompleteRecords(logFileContent, "Logged while the level is off"), 0U)
        << "A record rejected by the OFF level reached " << _logFile;

    const std::string stdErrContent = getStderrContent();
    EXPECT_THAT(stdErrContent,
                ::testing::Not(::testing::HasSubstr("Logged after the level was raised")));
}

// As StderrReceivesLogsAfterLevelRaised, with logging initialized by registering a user
// callback while the level is OFF.
TEST_F(TestBackendLogger, StderrReceivesLogsAfterLevelRaisedWithCallbackRegisteredFirst)
{
    CallbackCounter counter;
    EXPECT_EQ(hipdnn_backend::logging::setUserLogCallback(
                  countingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &counter),
              HIPDNN_STATUS_SUCCESS);

    EXPECT_EQ(hipdnn_backend::logging::setGlobalLogLevel(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    HIPDNN_BACKEND_LOG_INFO("Logged after the level was raised");

    // Shuts the logger down, which also unregisters the callback before counter goes away
    const std::string logContent = getStderrContent();
    EXPECT_THAT(logContent, ::testing::HasSubstr("Logged after the level was raised"));
    EXPECT_GT(counter.invocations.load(), 0);
}

// Port of the exploratory test Issue_C4_05_callback_unregisters_itself_deadlocks. A SYNC
// callback that unregisters itself from inside its own invocation returns, and receives no
// later message.
TEST_F(TestBackendLogger, SelfRemovalReturns)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    SelfRemovalState state;
    EXPECT_EQ(hipdnn_backend::logging::setUserLogCallback(
                  selfRemovingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &state),
              HIPDNN_STATUS_SUCCESS);

    runWithDeadline("logging to a SYNC callback that unregisters itself", [] {
        HIPDNN_BACKEND_LOG_INFO("First message, received by the callback");
        HIPDNN_BACKEND_LOG_INFO("Second message, logged after the callback unregistered");
    });

    EXPECT_EQ(state.removalStatus.load(), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(state.invocations.load(), 1);

    // Shuts the logger down, which also unregisters the callback before state goes away
    static_cast<void>(getStderrContent());
}

// Port of the exploratory test Issue_C4_05_callback_unregisters_itself_deadlocks, adding a
// callback instead of removing one: the registration returns and the added callback receives
// later messages.
TEST_F(TestBackendLogger, CallbackAddedFromCallbackReturns)
{
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_LEVEL", "info");

    AddingCallbackState state;
    EXPECT_EQ(hipdnn_backend::logging::setUserLogCallback(
                  addingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &state),
              HIPDNN_STATUS_SUCCESS);

    runWithDeadline("logging to a SYNC callback that registers another callback", [] {
        HIPDNN_BACKEND_LOG_INFO("First message, received by the registering callback");
        HIPDNN_BACKEND_LOG_INFO("Second message, received by both callbacks");
    });

    EXPECT_EQ(state.addStatus.load(), HIPDNN_STATUS_SUCCESS);
    EXPECT_GT(state.added.invocations.load(), 0);

    // Shuts the logger down, which also unregisters both callbacks before state goes away
    static_cast<void>(getStderrContent());
}

namespace
{

// The cases below exercise the public C entry points, which live in the hipDNN shared
// library and hold a logger state this binary's fixture cannot reset. Each one therefore
// re-runs its own body in a child process, where that logger starts uninitialized. The
// parent passes the log file path down in a test-specific variable, because the fixture
// unsets HIPDNN_LOG_FILE in SetUp.
constexpr const char* K_LOG_FILE_CHILD_ENV = "HIPDNN_TEST_LOG_FILE_CHILD";
constexpr const char* K_LOG_FILE_PATH_ENV = "HIPDNN_TEST_LOG_FILE_PATH";

constexpr int K_IMMEDIATE_RECORD_COUNT = 12;
constexpr const char* K_SEED_PREFIX = "almiopen3538-seed-prefix\n";

bool isLogFileChild()
{
    return !hipdnn_data_sdk::utilities::getEnv(K_LOG_FILE_CHILD_ENV).empty();
}

std::string immediateMarker(int index)
{
    return "almiopen3538-info-" + std::to_string(index);
}

struct SeverityMarker
{
    hipdnnSeverity_t severity;
    std::string marker;
};

std::vector<SeverityMarker> higherSeverityMarkers()
{
    return {{HIPDNN_SEV_WARN, "almiopen3538-warn"},
            {HIPDNN_SEV_ERROR, "almiopen3538-error"},
            {HIPDNN_SEV_FATAL, "almiopen3538-fatal"}};
}

// Destination configured while the level is OFF, which must stay unopened.
std::filesystem::path whileOffLogFile(const std::filesystem::path& logFile)
{
    return logFile.string() + ".while-off";
}

// Unregisters a user callback on every path, including a failed assertion, so no pool
// worker and no user data outlive the test.
class ScopedUserCallback
{
public:
    ScopedUserCallback(hipdnnUserLogCallback_t callback,
                       hipdnnUserLogCallbackHandle_t userHandle,
                       hipdnnLogCallbackMode_t mode)
        : _callback(callback)
        , _userHandle(userHandle)
        , _mode(mode)
    {
    }

    ~ScopedUserCallback()
    {
        static_cast<void>(
            hipdnnSetUserLogCallback_ext(_callback, HIPDNN_SEV_OFF, _mode, _userHandle));
    }

    ScopedUserCallback(const ScopedUserCallback&) = delete;
    ScopedUserCallback& operator=(const ScopedUserCallback&) = delete;
    ScopedUserCallback(ScopedUserCallback&&) = delete;
    ScopedUserCallback& operator=(ScopedUserCallback&&) = delete;

private:
    hipdnnUserLogCallback_t _callback;
    hipdnnUserLogCallbackHandle_t _userHandle;
    hipdnnLogCallbackMode_t _mode;
};

// An async callback parked on an explicit gate, so a later record can be checked while a
// user callback is still running.
struct HeldCallbackState
{
    std::mutex mutex;
    std::condition_variable entered;
    std::condition_variable released;
    std::string gateMarker;
    bool inCallback = false;
    bool release = false;
};

void holdingCallback(hipdnnUserLogCallbackHandle_t userHandle,
                     hipdnnSeverity_t /*severity*/,
                     const char* message)
{
    auto* state = static_cast<HeldCallbackState*>(userHandle);
    if(message == nullptr || std::string(message).find(state->gateMarker) == std::string::npos)
    {
        return;
    }

    std::unique_lock<std::mutex> lock(state->mutex);
    state->inCallback = true;
    state->entered.notify_all();
    // Bounded so a gate that is never released fails the test instead of hanging the suite.
    static_cast<void>(
        state->released.wait_for(lock, K_CALL_DEADLINE, [state] { return state->release; }));
    state->inCallback = false;
}

// Opens the gate. Declared after the ScopedUserCallback that removes the callback, so the
// callback is released before the unregistration waits for it.
class GateReleaser
{
public:
    explicit GateReleaser(HeldCallbackState& state)
        : _state(state)
    {
    }

    ~GateReleaser()
    {
        {
            const std::lock_guard<std::mutex> lock(_state.mutex);
            _state.release = true;
        }
        _state.released.notify_all();
    }

    GateReleaser(const GateReleaser&) = delete;
    GateReleaser& operator=(const GateReleaser&) = delete;
    GateReleaser(GateReleaser&&) = delete;
    GateReleaser& operator=(GateReleaser&&) = delete;

private:
    HeldCallbackState& _state;
};

// What a synchronous callback saw about its own invocation.
struct SyncObservation
{
    std::string marker;
    std::filesystem::path logFile;
    std::thread::id emittingThread;
    std::atomic<int> invocations{0};
    std::atomic<bool> ranOnEmittingThread{false};
    std::atomic<bool> recordWasInFile{false};
};

void observingSyncCallback(hipdnnUserLogCallbackHandle_t userHandle,
                           hipdnnSeverity_t /*severity*/,
                           const char* message)
{
    auto* observation = static_cast<SyncObservation*>(userHandle);
    if(message == nullptr || std::string(message).find(observation->marker) == std::string::npos)
    {
        return;
    }

    observation->ranOnEmittingThread.store(std::this_thread::get_id()
                                           == observation->emittingThread);
    observation->recordWasInFile.store(
        countCompleteRecords(readLogFile(observation->logFile), observation->marker) == 1U);
    observation->invocations.fetch_add(1);
}

} // namespace

// Public-API file visibility, checked in a fresh process. Separate from the device-gated
// TestBackendLoggerFreshProcess suite: nothing here needs a device.
class TestBackendLogFileFreshProcess : public TestBackendLogger
{
public:
    void TearDown() override
    {
        // Released after the visibility assertions, so a failing case cleans up as
        // completely as a passing one.
        if(!_stderrContentRetrieved)
        {
            static_cast<void>(getStderrContent());
        }
        TestBackendLogger::TearDown();
    }

protected:
    // Log file this process writes to, as passed down by the parent.
    static std::filesystem::path childLogFile()
    {
        return hipdnn_data_sdk::utilities::getEnv(K_LOG_FILE_PATH_ENV);
    }

    // Parent side: re-runs this test body in a fresh process directed at logFile, and
    // returns the child's exit status.
    static int runChildWritingTo(const std::filesystem::path& logFile)
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter childSentinel(
            K_LOG_FILE_CHILD_ENV, "1");
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter childPath(
            K_LOG_FILE_PATH_ENV, logFile.string());
        return hipdnn_test_sdk::utilities::runCurrentTestInChild();
    }

    // Child side: directs the shared library's logger at logFile and sets its level. The
    // destination is applied here, after the fixture unset it and before the first public
    // logging call opens it.
    static void enableChildFileLogging(const std::filesystem::path& logFile, hipdnnSeverity_t level)
    {
        hipdnn_data_sdk::utilities::setEnv("HIPDNN_LOG_FILE", logFile.string().c_str());
        EXPECT_EQ(hipdnnBackendSetGlobalLogLevel_ext(level), HIPDNN_STATUS_SUCCESS);
    }
};

// Every record accepted through hipdnnLoggingCallback_ext is readable in HIPDNN_LOG_FILE
// when that call returns: no sleep, no caller flush, no shutdown.
TEST_F(TestBackendLogFileFreshProcess, PublicApiRecordsAreReadableOnReturn)
{
    if(!isLogFileChild())
    {
        const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
        const auto logFile = scratch.path() / "immediate.log";

        EXPECT_EQ(runChildWritingTo(logFile), 0)
            << "the child reported a failure; its output names the record that was missing "
               "when its logging call returned";

        const std::string content = readLogFile(logFile);
        for(int i = 0; i < K_IMMEDIATE_RECORD_COUNT; ++i)
        {
            EXPECT_EQ(countCompleteRecords(content, immediateMarker(i)), 1U)
                << "record " << i << " is not in " << logFile;
        }
        for(const auto& higher : higherSeverityMarkers())
        {
            EXPECT_EQ(countCompleteRecords(content, higher.marker), 1U)
                << higher.marker << " is not in " << logFile;
        }
        return;
    }

    const auto logFile = childLogFile();
    ASSERT_FALSE(logFile.empty()) << K_LOG_FILE_PATH_ENV << " was not passed to the child";
    enableChildFileLogging(logFile, HIPDNN_SEV_INFO);

    for(int i = 0; i < K_IMMEDIATE_RECORD_COUNT; ++i)
    {
        const std::string marker = immediateMarker(i);
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, marker.c_str());
        ASSERT_EQ(countCompleteRecords(readLogFile(logFile), marker), 1U)
            << "record " << i << " was not readable when hipdnnLoggingCallback_ext returned";
    }

    for(const auto& higher : higherSeverityMarkers())
    {
        hipdnnLoggingCallback_ext(higher.severity, higher.marker.c_str());
        ASSERT_EQ(countCompleteRecords(readLogFile(logFile), higher.marker), 1U)
            << higher.marker << " was not readable when hipdnnLoggingCallback_ext returned";
    }
}

// The file destination is opened by the first accepted record, appends to what is already
// there, and keeps rejecting records below the level.
TEST_F(TestBackendLogFileFreshProcess, AppendsToSeededFileAndEnablesLazily)
{
    if(!isLogFileChild())
    {
        const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
        const auto logFile = scratch.path() / "append.log";
        {
            std::ofstream seed(logFile, std::ios::binary);
            ASSERT_TRUE(seed.is_open()) << "could not seed " << logFile;
            seed << K_SEED_PREFIX;
        }

        EXPECT_EQ(runChildWritingTo(logFile), 0) << "the child reported a failure";

        EXPECT_FALSE(std::filesystem::exists(whileOffLogFile(logFile)))
            << "a log file was created while the level was OFF";

        const std::string content = readLogFile(logFile);
        EXPECT_THAT(content, ::testing::StartsWith(K_SEED_PREFIX));
        EXPECT_EQ(countCompleteRecords(content, "almiopen3538-while-off"), 0U);
        EXPECT_EQ(countCompleteRecords(content, "almiopen3538-first-accepted"), 1U);
        EXPECT_EQ(countCompleteRecords(content, "almiopen3538-below-threshold"), 0U);
        EXPECT_EQ(countCompleteRecords(content, "almiopen3538-error-accepted"), 1U);
        return;
    }

    const auto logFile = childLogFile();
    ASSERT_FALSE(logFile.empty()) << K_LOG_FILE_PATH_ENV << " was not passed to the child";

    const auto whileOff = whileOffLogFile(logFile);
    enableChildFileLogging(whileOff, HIPDNN_SEV_OFF);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "almiopen3538-while-off");
    ASSERT_FALSE(std::filesystem::exists(whileOff))
        << "a log file was created while the level was OFF: " << whileOff;

    enableChildFileLogging(logFile, HIPDNN_SEV_INFO);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "almiopen3538-first-accepted");
    std::string content = readLogFile(logFile);
    ASSERT_EQ(countCompleteRecords(content, "almiopen3538-first-accepted"), 1U)
        << "the first accepted record was not readable when its logging call returned";
    EXPECT_THAT(content, ::testing::StartsWith(K_SEED_PREFIX));

    EXPECT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_ERROR), HIPDNN_STATUS_SUCCESS);
    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "almiopen3538-below-threshold");
    hipdnnLoggingCallback_ext(HIPDNN_SEV_ERROR, "almiopen3538-error-accepted");
    content = readLogFile(logFile);
    EXPECT_EQ(countCompleteRecords(content, "almiopen3538-below-threshold"), 0U)
        << "a record below the level reached the log file";
    EXPECT_EQ(countCompleteRecords(content, "almiopen3538-error-accepted"), 1U)
        << "the error record was not readable when its logging call returned";
}

// Records that completed before the process is killed outright are in the file: nothing is
// left to an exit handler. The kill is the ticket's reproduction, without its timing.
TEST_F(TestBackendLogFileFreshProcess, RecordsSurviveSigkill)
{
#if defined(__linux__)
    if(!isLogFileChild())
    {
        const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
        const auto logFile = scratch.path() / "sigkill.log";

        // runCurrentTestInChild() reports a signalled child as minus the signal number; a
        // shell between the two reports 128 plus the signal number as its own exit code.
        const int status = runChildWritingTo(logFile);
        EXPECT_TRUE(status == -SIGKILL || status == 128 + SIGKILL)
            << "expected the child to be killed by SIGKILL (" << -SIGKILL << " or " << 128 + SIGKILL
            << "), got " << status << "; a normal exit means it never reached the kill";

        const std::string content = readLogFile(logFile);
        for(int i = 0; i < K_IMMEDIATE_RECORD_COUNT; ++i)
        {
            EXPECT_EQ(countCompleteRecords(content, immediateMarker(i)), 1U)
                << "record " << i << " was lost when the process was killed";
        }
        return;
    }

    const auto logFile = childLogFile();
    ASSERT_FALSE(logFile.empty()) << K_LOG_FILE_PATH_ENV << " was not passed to the child";
    enableChildFileLogging(logFile, HIPDNN_SEV_INFO);

    for(int i = 0; i < K_IMMEDIATE_RECORD_COUNT; ++i)
    {
        hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, immediateMarker(i).c_str());
    }

    std::raise(SIGKILL);
    FAIL() << "the child survived SIGKILL";
#else
    GTEST_SKIP() << "Preservation across an uncatchable kill is checked on Linux";
#endif
}

// A record reaches the file even while a registered async callback is still running: the
// file does not wait behind user code.
TEST_F(TestBackendLogFileFreshProcess, FileRecordIsReadableWhileAsyncCallbackIsHeld)
{
    if(!isLogFileChild())
    {
        const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
        const auto logFile = scratch.path() / "async-callback.log";

        EXPECT_EQ(runChildWritingTo(logFile), 0) << "the child reported a failure";

        const std::string content = readLogFile(logFile);
        EXPECT_EQ(countCompleteRecords(content, "almiopen3538-isolated"), 1U);
        return;
    }

    const auto logFile = childLogFile();
    ASSERT_FALSE(logFile.empty()) << K_LOG_FILE_PATH_ENV << " was not passed to the child";
    enableChildFileLogging(logFile, HIPDNN_SEV_INFO);

    HeldCallbackState state;
    state.gateMarker = "almiopen3538-gate";
    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  holdingCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_ASYNC, &state),
              HIPDNN_STATUS_SUCCESS);
    const ScopedUserCallback unregisterCallback(holdingCallback, &state, HIPDNN_LOG_CALLBACK_ASYNC);
    const GateReleaser releaseGate(state);

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, state.gateMarker.c_str());
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        // A failure watchdog, not a delay: the check below needs a callback that is running.
        ASSERT_TRUE(state.entered.wait_for(lock, K_CALL_DEADLINE, [&state] {
            return state.inCallback;
        })) << "the async callback never ran";
    }

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, "almiopen3538-isolated");
    EXPECT_EQ(countCompleteRecords(readLogFile(logFile), "almiopen3538-isolated"), 1U)
        << "the record was not in the log file while an async user callback was held";

    const std::lock_guard<std::mutex> lock(state.mutex);
    EXPECT_TRUE(state.inCallback)
        << "the callback finished before the check, so the read proves no isolation";
}

// A synchronous callback still runs on the thread that logged, and finds its own record
// already in the file.
TEST_F(TestBackendLogFileFreshProcess, SyncCallbackRunsOnEmittingThreadAfterFileRecord)
{
    if(!isLogFileChild())
    {
        const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("backend_log_file");
        const auto logFile = scratch.path() / "sync-callback.log";

        EXPECT_EQ(runChildWritingTo(logFile), 0) << "the child reported a failure";

        EXPECT_EQ(countCompleteRecords(readLogFile(logFile), "almiopen3538-sync"), 1U);
        return;
    }

    const auto logFile = childLogFile();
    ASSERT_FALSE(logFile.empty()) << K_LOG_FILE_PATH_ENV << " was not passed to the child";
    enableChildFileLogging(logFile, HIPDNN_SEV_INFO);

    SyncObservation observation;
    observation.marker = "almiopen3538-sync";
    observation.logFile = logFile;
    observation.emittingThread = std::this_thread::get_id();

    ASSERT_EQ(hipdnnSetUserLogCallback_ext(
                  observingSyncCallback, HIPDNN_SEV_INFO, HIPDNN_LOG_CALLBACK_SYNC, &observation),
              HIPDNN_STATUS_SUCCESS);
    const ScopedUserCallback unregisterCallback(
        observingSyncCallback, &observation, HIPDNN_LOG_CALLBACK_SYNC);

    hipdnnLoggingCallback_ext(HIPDNN_SEV_INFO, observation.marker.c_str());

    EXPECT_EQ(observation.invocations.load(), 1);
    EXPECT_TRUE(observation.ranOnEmittingThread.load())
        << "the synchronous callback did not run on the thread that logged";
    EXPECT_TRUE(observation.recordWasInFile.load())
        << "the record was not in the log file when the synchronous callback ran";
}
