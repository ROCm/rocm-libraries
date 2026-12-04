// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "handle_test_exit_codes.hpp"
#include "testing_multi_gpu.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    using namespace hipblaslt_handle_test_exit;

    // Well above the few seconds a child takes, including device setup under
    // AddressSanitizer, so only a hung child hits it.
    constexpr int kChildTimeoutSec = 120;
} // namespace

namespace hipblaslt_handle_create_errors
{
    // Runs in a copy of hipblaslt-test started with no visible device, before
    // main() looks for one. The library's old exit(EXIT_FAILURE) ends this
    // process with 1, which matches none of the codes in handle_test_exit_codes.hpp.
    int run_no_device_child()
    {
        int devices = 0;
        if(hipGetDeviceCount(&devices) == hipSuccess && devices > 0)
            return kChildDeviceVisible;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        std::fprintf(stderr,
                     "hipblasLtCreate returned %d, expected HIPBLAS_STATUS_INTERNAL_ERROR (%d)\n",
                     int(status),
                     int(HIPBLAS_STATUS_INTERNAL_ERROR));
        return status == HIPBLAS_STATUS_INTERNAL_ERROR && handle == nullptr ? kChildReturnedStatus
                                                                            : kChildFailed;
    }
} // namespace hipblaslt_handle_create_errors

namespace
{
    // HIP refuses hipMalloc and hipFree while a stream captures in global mode,
    // so both calls fail inside the library and each function must return a
    // status. The refused destroy keeps the handle, and destroying it again after
    // the capture frees its memory, so the child exits with nothing allocated.
    // Direct hipMalloc and hipFree calls after the library calls decide whether
    // this runtime refuses them, so a library that hides the failure cannot skip.
    void createAndDestroyWhileCapturingAndExit()
    {
        hipblasLtHandle_t handle = nullptr;
        void*             probe  = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS
           || hipMalloc(&probe, 256) != hipSuccess)
            std::exit(kChildFailed);
        hipStream_t stream = nullptr;
        if(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess
           || hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess)
            std::exit(kChildFailed);

        hipblasLtHandle_t other         = nullptr;
        const auto        created       = hipblasLtCreate(&other);
        const auto        destroyed     = hipblasLtDestroy(handle);
        void*             probe2        = nullptr;
        const bool        mallocAllowed = hipMalloc(&probe2, 256) == hipSuccess;
        const bool        freeAllowed   = hipFree(probe) == hipSuccess;

        hipGraph_t graph = nullptr;
        static_cast<void>(hipStreamEndCapture(stream, &graph));
        if(graph != nullptr)
            static_cast<void>(hipGraphDestroy(graph));
        static_cast<void>(hipGetLastError());

        if(mallocAllowed)
            static_cast<void>(hipFree(probe2));
        if(!freeAllowed)
            static_cast<void>(hipFree(probe));
        const bool otherLeftSet = created != HIPBLAS_STATUS_SUCCESS && other != nullptr;
        if(created == HIPBLAS_STATUS_SUCCESS)
            static_cast<void>(hipblasLtDestroy(other));
        const auto retried = destroyed == HIPBLAS_STATUS_NOT_SUPPORTED ? hipblasLtDestroy(handle)
                                                                       : HIPBLAS_STATUS_SUCCESS;
        static_cast<void>(hipStreamDestroy(stream));
        std::fprintf(stderr,
                     "during capture: hipblasLtCreate returned %d (expected %d), "
                     "hipblasLtDestroy returned %d (expected %d); "
                     "after capture: hipblasLtDestroy returned %d (expected %d)\n",
                     int(created),
                     int(HIPBLAS_STATUS_INTERNAL_ERROR),
                     int(destroyed),
                     int(HIPBLAS_STATUS_NOT_SUPPORTED),
                     int(retried),
                     int(HIPBLAS_STATUS_SUCCESS));

        if(mallocAllowed || freeAllowed)
            std::exit(kChildCaptureAllowed);
        if(created != HIPBLAS_STATUS_INTERNAL_ERROR || otherLeftSet
           || destroyed != HIPBLAS_STATUS_NOT_SUPPORTED || retried != HIPBLAS_STATUS_SUCCESS)
            std::exit(kChildFailed);
        std::exit(kChildReturnedStatus);
    }

    TEST(HandleCreateErrors, smoke_CreateWithNoVisibleDeviceReturnsStatus)
    {
        std::vector<pid_t> pids(1, -1);
        const int          spawned = hipblaslt_bench::spawn_rank(
            "--handle-create-no-device-child", 0, 1, 0, {{"HIP_VISIBLE_DEVICES", "-1"}}, pids[0]);
        ASSERT_EQ(spawned, 0) << "posix_spawn -> errno " << spawned;

        std::vector<int> codes;
        if(!hipblaslt_bench::wait_for_ranks(pids, codes, kChildTimeoutSec))
        {
            hipblaslt_bench::kill_ranks(pids);
            FAIL() << "the child did not finish within " << kChildTimeoutSec << "s";
        }
        if(codes[0] == kChildDeviceVisible)
            GTEST_SKIP() << "HIP_VISIBLE_DEVICES=-1 did not hide the device";
        EXPECT_EQ(codes[0], kChildReturnedStatus)
            << "exit code 1 means hipblasLtCreate ended the process instead of returning";
    }

    TEST(HandleCreateErrors, smoke_CreateAndDestroyDuringCaptureReturnStatus)
    {
        // The library's old exit() would end the whole test run, so the case runs
        // in a newly started copy of this binary.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        bool captureAllowed = false;
        auto passOrSkip     = [&captureAllowed](int status) {
            captureAllowed = ::testing::ExitedWithCode(kChildCaptureAllowed)(status);
            return captureAllowed || ::testing::ExitedWithCode(kChildReturnedStatus)(status);
        };
        EXPECT_EXIT(createAndDestroyWhileCapturingAndExit(), passOrSkip, "");
        if(captureAllowed)
            GTEST_SKIP() << "this HIP runtime allows hipMalloc or hipFree during global capture";
    }

    // hipblaslt-test-handle-faults replaces HIP functions for its whole process, so
    // it is a separate executable installed next to this one. It makes each HIP
    // call in hipblasLtCreate and hipblasLtDestroy fail in turn and checks the
    // status and the device buffers left allocated.
    TEST(HandleCreateErrors, smoke_FaultInjectionHelper)
    {
#ifndef HIPBLASLT_HANDLE_FAULTS_HELPER
        GTEST_SKIP() << "hipblaslt-test-handle-faults is built only with a shared library";
#else
        char          self[PATH_MAX] = {};
        const ssize_t length         = readlink("/proc/self/exe", self, sizeof(self) - 1);
        ASSERT_GT(length, 0);
        std::string helper(self, size_t(length));
        helper = helper.substr(0, helper.rfind('/') + 1) + "hipblaslt-test-handle-faults";

        // The helper runs its own gtest cases, so it must not pick up this run's
        // filter, sharding, or output file.
        std::vector<char*> envp;
        for(char** entry = environ; *entry != nullptr; ++entry)
            if(std::strncmp(*entry, "GTEST_", 6) != 0)
                envp.push_back(*entry);
        envp.push_back(nullptr);
        char* const argv[] = {helper.data(), nullptr};

        std::vector<pid_t> pids(1, -1);
        const int          spawned
            = posix_spawn(&pids[0], helper.c_str(), nullptr, nullptr, argv, envp.data());
        ASSERT_EQ(spawned, 0) << "posix_spawn " << helper << " -> errno " << spawned;

        std::vector<int> codes;
        if(!hipblaslt_bench::wait_for_ranks(pids, codes, kChildTimeoutSec))
        {
            hipblaslt_bench::kill_ranks(pids);
            FAIL() << helper << " did not finish within " << kChildTimeoutSec << "s";
        }
        if(codes[0] == kHelperNoDevice)
            GTEST_SKIP() << "the helper found no visible device";
        EXPECT_EQ(codes[0], 0) << helper << " failed; its output is above";
#endif
    }
} // namespace
