// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#ifdef HIPBLASLT_HANDLE_FAULTS_HELPER
#include <chrono>
#include <climits>
#include <csignal>
#include <cstring>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

extern char** environ;
#endif

namespace
{
    TEST(HandleLifecycle, smoke_CreateAndDestroyLeaveNoHipError)
    {
        static_cast<void>(hipGetLastError());
        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_NE(handle, nullptr);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }

    // The handle frees its buffers on its own device and gives the caller's back.
    TEST(HandleLifecycle, smoke_DestroyFromAnotherDeviceRestoresIt)
    {
        int devices = 0;
        ASSERT_EQ(hipGetDeviceCount(&devices), hipSuccess);
        if(devices < 2)
            GTEST_SKIP() << "needs two devices";
        int original = -1;
        ASSERT_EQ(hipGetDevice(&original), hipSuccess);
        ASSERT_EQ(hipSetDevice(1), hipSuccess);
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        int current = -1;
        EXPECT_EQ(hipGetDevice(&current), hipSuccess);
        EXPECT_EQ(current, 0);
        static_cast<void>(hipSetDevice(original));
    }

    // HIP refuses hipMalloc during a global stream capture, so creation fails
    // inside the library and must come back as a status with *handle NULL.
    TEST(HandleLifecycle, smoke_CreateDuringCaptureReturnsStatus)
    {
        hipStream_t stream = nullptr;
        ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
        hipblasLtHandle_t handle        = reinterpret_cast<hipblasLtHandle_t>(&stream);
        const auto        status        = hipblasLtCreate(&handle);
        void*             probe         = nullptr;
        const bool        mallocAllowed = hipMalloc(&probe, 256) == hipSuccess;
        hipGraph_t        graph         = nullptr;
        static_cast<void>(hipStreamEndCapture(stream, &graph));
        if(graph != nullptr)
            static_cast<void>(hipGraphDestroy(graph));
        static_cast<void>(hipGetLastError());
        if(mallocAllowed)
            static_cast<void>(hipFree(probe));
        if(status == HIPBLAS_STATUS_SUCCESS)
            static_cast<void>(hipblasLtDestroy(handle));
        static_cast<void>(hipStreamDestroy(stream));
        if(mallocAllowed)
            GTEST_SKIP() << "this HIP runtime allows hipMalloc during a global capture";
        EXPECT_NE(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(handle, nullptr);
    }

#ifdef HIPBLASLT_HANDLE_FAULTS_HELPER
    // Runs hipblaslt-test-handle-faults, installed next to this binary, with
    // `args` and this environment plus `extra`, minus this run's gtest
    // settings. Returns its wait status, or -1 if it couldn't be started or
    // didn't finish in time.
    int runFaultsHelper(std::vector<std::string>                                args,
                        const std::vector<std::pair<std::string, std::string>>& extra,
                        std::string&                                            detail)
    {
        char          self[PATH_MAX] = {};
        const ssize_t length         = readlink("/proc/self/exe", self, sizeof(self) - 1);
        if(length <= 0)
            return -1;
        std::string helper(self, size_t(length));
        helper = helper.substr(0, helper.rfind('/') + 1) + "hipblaslt-test-handle-faults";

        std::vector<std::string> env;
        for(char** entry = environ; *entry != nullptr; ++entry)
        {
            bool replaced = std::strncmp(*entry, "GTEST_", 6) == 0;
            for(const auto& [name, value] : extra)
                replaced = replaced
                           || (std::strncmp(*entry, name.c_str(), name.size()) == 0
                               && (*entry)[name.size()] == '=');
            if(!replaced)
                env.emplace_back(*entry);
        }
        for(const auto& [name, value] : extra)
            env.push_back(name + "=" + value);
        std::vector<char*> envp;
        for(std::string& e : env)
            envp.push_back(e.data());
        envp.push_back(nullptr);
        args.insert(args.begin(), helper);
        std::vector<char*> argv;
        for(std::string& a : args)
            argv.push_back(a.data());
        argv.push_back(nullptr);

        pid_t pid = -1;
        if(const int err
           = posix_spawn(&pid, helper.c_str(), nullptr, nullptr, argv.data(), envp.data()))
        {
            detail = "posix_spawn " + helper + ": " + std::strerror(err);
            return -1;
        }
        // Well above the seconds the helper takes under AddressSanitizer.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
        int        status   = 0;
        while(waitpid(pid, &status, WNOHANG) == 0)
        {
            if(std::chrono::steady_clock::now() > deadline)
            {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                detail = helper + " did not finish within 5 minutes";
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        detail = WIFSIGNALED(status)
                     ? helper + " died from signal " + std::to_string(WTERMSIG(status))
                     : helper + " exited with " + std::to_string(WEXITSTATUS(status));
        return status;
    }

    bool exitedCleanly(int status)
    {
        return status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    TEST(HandleLifecycle, smoke_FaultInjection)
    {
        std::string detail;
        EXPECT_TRUE(exitedCleanly(runFaultsHelper({}, {}, detail)))
            << detail << "; its output is above";
    }

    TEST(HandleLifecycle, smoke_FailedFreeIsNamedInTheErrorLog)
    {
        std::string detail;
        const int   status = runFaultsHelper(
            {"--gtest_filter=HandleErrorLog.*", "--gtest_also_run_disabled_tests"}, {}, detail);
        EXPECT_TRUE(exitedCleanly(status)) << detail << "; its output is above";
    }

    TEST(HandleLifecycle, smoke_DestroyWithAnUnwritableLogFile)
    {
        std::string detail;
        const int   status = runFaultsHelper(
            {"--gtest_filter=HandleUnwritableLog.*", "--gtest_also_run_disabled_tests"},
            {},
            detail);
        EXPECT_TRUE(exitedCleanly(status)) << detail << "; its output is above";
    }

    TEST(HandleLifecycle, smoke_DestroyWithAnUnwritableApiLogFile)
    {
        std::string detail;
        const int   status = runFaultsHelper(
            {"--gtest_filter=HandleUnwritableApiLog.*", "--gtest_also_run_disabled_tests"},
            {},
            detail);
        EXPECT_TRUE(exitedCleanly(status)) << detail << "; its output is above";
    }

    TEST(HandleLifecycle, smoke_CreateWithNoVisibleDeviceReturnsStatus)
    {
        std::string detail;
        const int   status = runFaultsHelper(
            {"--gtest_filter=HandleNoDevice.*", "--gtest_also_run_disabled_tests"},
            {{"HIP_VISIBLE_DEVICES", "-1"}},
            detail);
        EXPECT_TRUE(exitedCleanly(status)) << detail << "; its output is above";
    }
#endif
} // namespace
