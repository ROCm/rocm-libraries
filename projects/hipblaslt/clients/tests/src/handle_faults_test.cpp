// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// hipblaslt-test-handle-faults makes one chosen HIP call inside hipblasLtCreate or
// hipblasLtDestroy fail, then checks the returned status and which buffers are
// still allocated. This executable exports its own hipMalloc, hipMemset, hipFree,
// hipHostMalloc, hipHostFree, hipHostGetDevicePointer, hipMemcpy, hipGetDevice
// and hipGetDevicePropertiesR0600, and libhipblaslt binds to them ahead of
// libamdhip64's. Keep these definitions out of
// hipblaslt-test, which runs this binary from
// HandleCreateErrors.smoke_FaultInjectionHelper.
//
// dlfcn.h, signal.h, spawn.h, sys/wait.h and unistd.h are POSIX headers, and the
// interposition also relies on ELF symbol binding (RTLD_NEXT). CMake builds this
// file only when not on Windows and with a shared libhipblaslt.
#include "handle_test_exit_codes.hpp"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace
{
    // Synchronizer, StreamKFlags and, with HIPBLASLT_CHECK_NUMERICS=1, the
    // check-numerics flag.
    constexpr size_t kHandleBuffers = 3;

    constexpr const char* kLogChildMarker      = "HIPBLASLT_TEST_HANDLE_FAULTS_LOG_CHILD";
    constexpr const char* kAdaptiveChildMarker = "HIPBLASLT_TEST_HANDLE_FAULTS_ADAPTIVE_CHILD";

    // A fault either returns `error` from the call or, when `throws` is set,
    // throws std::bad_alloc out of it. It hits the nth call, or every call when
    // `every` is set.
    struct Fault
    {
        const char* call   = nullptr;
        int         nth    = 0;
        hipError_t  error  = hipSuccess;
        bool        throws = false;
        bool        every  = false;
    };

    // Only calls made on the test thread while `active` is set count, and only
    // the outermost one, so HIP calling its own exported functions doesn't. The
    // state is never destroyed, because HIP can call these functions at exit.
    struct State
    {
        bool                       active = false;
        std::array<Fault, 2>       faults;
        int                        injected = 0;
        std::map<std::string, int> calls;
        std::vector<void*>         allocated;
        std::vector<void*>         live;
        std::vector<void*>         host;
        std::vector<void*>         freed;
        std::vector<void*>         hostFreed;
    };
    State&                state      = *new State;
    const std::thread::id testThread = std::this_thread::get_id();
    thread_local int      depth      = 0;

    bool onTestThread()
    {
        return std::this_thread::get_id() == testThread;
    }

    struct Outermost
    {
        Outermost()
        {
            ++depth;
        }
        ~Outermost()
        {
            --depth;
        }
        bool counts() const
        {
            return depth == 1 && onTestThread() && state.active;
        }
    };

    // Returns the error to inject into this call, or hipSuccess to make the real call.
    hipError_t inject(const Outermost& scope, const char* call)
    {
        if(!scope.counts())
            return hipSuccess;
        const int n = ++state.calls[call];
        for(const Fault& fault : state.faults)
            if(fault.call != nullptr && std::strcmp(fault.call, call) == 0
               && (fault.every || n == fault.nth))
            {
                ++state.injected;
                if(fault.throws)
                    throw std::bad_alloc();
                return fault.error;
            }
        return hipSuccess;
    }

    // Lets the concurrent retry case hold two threads inside hipFree at once. A
    // hipFree of a listed buffer, on any thread, counts the free and waits until
    // `parties` such frees have started, or gives up after a timeout.
    struct Rendezvous
    {
        std::atomic<bool>       on{false};
        std::mutex              mutex;
        std::condition_variable started;
        std::vector<void*>      buffers;
        std::map<void*, int>    frees;
        int                     arrivals = 0;
        int                     parties  = 0;
        bool                    timedOut = false;
    };
    Rendezvous& rendezvous = *new Rendezvous;

    void meetInFree(void* ptr)
    {
        if(!rendezvous.on.load())
            return;
        std::unique_lock<std::mutex> lock(rendezvous.mutex);
        if(std::count(rendezvous.buffers.begin(), rendezvous.buffers.end(), ptr) == 0)
            return;
        ++rendezvous.frees[ptr];
        ++rendezvous.arrivals;
        rendezvous.started.notify_all();
        if(!rendezvous.started.wait_for(lock, std::chrono::seconds(10), [] {
               return rendezvous.arrivals >= rendezvous.parties;
           }))
            rendezvous.timedOut = true;
    }

    template <class Function>
    Function real(const char* name)
    {
        void* symbol = dlsym(RTLD_NEXT, name);
        if(symbol == nullptr)
            std::abort();
        return reinterpret_cast<Function>(symbol);
    }
} // namespace

extern "C" hipError_t hipMalloc(void** ptr, size_t size)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void**, size_t)>("hipMalloc");
    if(hipError_t e = inject(scope, "hipMalloc"); e != hipSuccess)
        return e;
    const hipError_t e = next(ptr, size);
    if(e == hipSuccess && scope.counts())
    {
        state.allocated.push_back(*ptr);
        state.live.push_back(*ptr);
    }
    return e;
}

extern "C" hipError_t hipFree(void* ptr)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void*)>("hipFree");
    if(depth == 1)
        meetInFree(ptr);
    if(hipError_t e = ptr == nullptr ? hipSuccess : inject(scope, "hipFree"); e != hipSuccess)
        return e;
    const hipError_t e = next(ptr);
    if(e == hipSuccess && ptr != nullptr && onTestThread())
    {
        state.live.erase(std::remove(state.live.begin(), state.live.end(), ptr), state.live.end());
        if(scope.counts())
            state.freed.push_back(ptr);
    }
    return e;
}

extern "C" hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void**, size_t, unsigned int)>("hipHostMalloc");
    if(hipError_t e = inject(scope, "hipHostMalloc"); e != hipSuccess)
        return e;
    const hipError_t e = next(ptr, size, flags);
    if(e == hipSuccess && scope.counts())
    {
        state.allocated.push_back(*ptr);
        state.live.push_back(*ptr);
        state.host.push_back(*ptr);
    }
    return e;
}

extern "C" hipError_t hipHostFree(void* ptr)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void*)>("hipHostFree");
    if(hipError_t e = ptr == nullptr ? hipSuccess : inject(scope, "hipHostFree"); e != hipSuccess)
        return e;
    const hipError_t e = next(ptr);
    if(e == hipSuccess && ptr != nullptr && onTestThread())
    {
        state.live.erase(std::remove(state.live.begin(), state.live.end(), ptr), state.live.end());
        if(scope.counts())
            state.hostFreed.push_back(ptr);
    }
    return e;
}

extern "C" hipError_t hipHostGetDevicePointer(void** devPtr, void* hstPtr, unsigned int flags)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void**, void*, unsigned int)>("hipHostGetDevicePointer");
    if(hipError_t e = inject(scope, "hipHostGetDevicePointer"); e != hipSuccess)
        return e;
    return next(devPtr, hstPtr, flags);
}

extern "C" hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void*, const void*, size_t, hipMemcpyKind)>("hipMemcpy");
    if(hipError_t e = inject(scope, "hipMemcpy"); e != hipSuccess)
        return e;
    return next(dst, src, sizeBytes, kind);
}

extern "C" hipError_t hipMemset(void* dst, int value, size_t sizeBytes)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(void*, int, size_t)>("hipMemset");
    if(hipError_t e = inject(scope, "hipMemset"); e != hipSuccess)
        return e;
    return next(dst, value, sizeBytes);
}

extern "C" hipError_t hipGetDevice(int* deviceId)
{
    Outermost   scope;
    static auto next = real<hipError_t (*)(int*)>("hipGetDevice");
    if(hipError_t e = inject(scope, "hipGetDevice"); e != hipSuccess)
        return e;
    return next(deviceId);
}

extern "C" hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int deviceId)
{
    Outermost   scope;
    static auto next
        = real<hipError_t (*)(hipDeviceProp_tR0600*, int)>("hipGetDevicePropertiesR0600");
    if(hipError_t e = inject(scope, "hipGetDeviceProperties"); e != hipSuccess)
        return e;
    return next(prop, deviceId);
}

namespace
{
    void arm(Fault first = {}, Fault second = {})
    {
        state.faults   = {first, second};
        state.injected = 0;
        state.calls.clear();
        state.freed.clear();
        state.hostFreed.clear();
    }

    // Frees what an unfixed library leaked, so one failing case can't run the
    // next one out of device memory.
    void releaseLive()
    {
        state.active = false;
        for(void* p : std::vector<void*>(state.live))
            if(std::count(state.host.begin(), state.host.end(), p) != 0)
                static_cast<void>(hipHostFree(p));
            else
                static_cast<void>(hipFree(p));
        state.live.clear();
    }

    // Creates a handle with every allocation recorded. With
    // HIPBLASLT_CHECK_NUMERICS=1 the handle owns a third device buffer, which
    // rocblaslt_destroy frees only when it goes on to delete the handle. The
    // recorded allocations show which buffers were freed; they don't show the
    // host handle itself was deleted, which LeakSanitizer checks in the ASAN lanes.
    // Returns NULL, after recording a failure and releasing what was allocated,
    // when the handle or its three buffers can't be set up.
    hipblasLtHandle_t createTracked(size_t buffers = kHandleBuffers)
    {
        state                    = State{};
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        if(status == HIPBLAS_STATUS_SUCCESS && state.allocated.size() == buffers)
            return handle;
        ADD_FAILURE()
            << "hipblasLtCreate returned " << int(status) << " with " << state.allocated.size()
            << " buffers; expected success with " << buffers
            << " (Synchronizer, StreamKFlags, check-numerics, and its host mirror if any)";
        state.active = false;
        if(status == HIPBLAS_STATUS_SUCCESS)
            static_cast<void>(hipblasLtDestroy(handle));
        releaseLive();
        return nullptr;
    }

    // Only NOT_SUPPORTED leaves the handle valid for another destroy. Any other
    // status consumed it, so the case records the failure, frees what it tracked,
    // and must not touch the handle again.
    bool keptForRetry(hipblasStatus_t status)
    {
        if(status == HIPBLAS_STATUS_NOT_SUPPORTED)
            return true;
        ADD_FAILURE() << "hipblasLtDestroy returned " << int(status)
                      << ", expected HIPBLAS_STATUS_NOT_SUPPORTED with the handle kept";
        releaseLive();
        return false;
    }

    struct CreateCase
    {
        const char*     name;
        Fault           fault;
        Fault           cleanupFault;
        hipblasStatus_t expected;
        size_t          leaked;
    };

    class HandleFaults_Create : public ::testing::TestWithParam<CreateCase>
    {
    };

    TEST_P(HandleFaults_Create, ReturnsStatusAndFreesBuffers)
    {
        const CreateCase& c = GetParam();
        state               = State{};
        arm(c.fault, c.cleanupFault);
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        state.active             = false;

        EXPECT_EQ(state.injected, c.cleanupFault.call == nullptr ? 1 : 2)
            << "a call chosen to fail was never made";
        EXPECT_EQ(status, c.expected);
        EXPECT_EQ(handle, nullptr);
        EXPECT_EQ(state.live.size(), c.leaked) << "device buffers still allocated";
        if(handle != nullptr && status == HIPBLAS_STATUS_SUCCESS)
            static_cast<void>(hipblasLtDestroy(handle));
        releaseLive();
    }

    INSTANTIATE_TEST_SUITE_P(
        Fault,
        HandleFaults_Create,
        ::testing::Values(CreateCase{"FirstMalloc",
                                     {"hipMalloc", 1, hipErrorMemoryAllocation},
                                     {},
                                     HIPBLAS_STATUS_ALLOC_FAILED,
                                     0},
                          CreateCase{"FirstMemset",
                                     {"hipMemset", 1, hipErrorInvalidValue},
                                     {},
                                     HIPBLAS_STATUS_INTERNAL_ERROR,
                                     0},
                          CreateCase{"SecondMalloc",
                                     {"hipMalloc", 2, hipErrorMemoryAllocation},
                                     {},
                                     HIPBLAS_STATUS_ALLOC_FAILED,
                                     0},
                          CreateCase{"SecondMemset",
                                     {"hipMemset", 2, hipErrorInvalidValue},
                                     {},
                                     HIPBLAS_STATUS_INTERNAL_ERROR,
                                     0},
                          CreateCase{"GetDevice",
                                     {"hipGetDevice", 1, hipErrorNoDevice},
                                     {},
                                     HIPBLAS_STATUS_INTERNAL_ERROR,
                                     0},
                          // The handle constructor's failure reaches hipblasLtCreate as
                          // rocblaslt_create's status, not as an exception.
                          CreateCase{"HandleConstructor",
                                     {"hipGetDeviceProperties", 1, hipErrorInvalidDevice},
                                     {},
                                     HIPBLAS_STATUS_NOT_INITIALIZED,
                                     0},
                          // An exception from the handle constructor reaches
                          // hipblasLtCreate's own handler instead.
                          CreateCase{"HandleConstructorThrows",
                                     {"hipGetDeviceProperties", 1, hipSuccess, true},
                                     {},
                                     HIPBLAS_STATUS_ALLOC_FAILED,
                                     0}),
        [](const ::testing::TestParamInfo<CreateCase>& info) { return info.param.name; });

    // A capture that another thread starts mid-create can make the rollback free of
    // the Synchronizer fail too. Create still returns its error and leaves the
    // handle NULL, but the library keeps the buffer instead of dropping it. Every
    // hipFree is refused, so the retry at the start of create keeps the buffers
    // earlier calls left too. Returns the new buffer, still allocated, or NULL
    // after recording a failure.
    void* refuseRollbackFree()
    {
        arm({"hipMalloc", 2, hipErrorMemoryAllocation},
            {"hipFree", 0, hipErrorStreamCaptureUnsupported, false, true});
        const std::vector<void*> before = state.live;
        state.active                    = true;
        hipblasLtHandle_t handle        = nullptr;
        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_ALLOC_FAILED);
        EXPECT_EQ(handle, nullptr);
        EXPECT_EQ(state.calls["hipMalloc"], 2);
        EXPECT_GE(state.calls["hipFree"], 1) << "the rollback free was never made";
        std::vector<void*> added;
        for(void* p : state.live)
            if(std::count(before.begin(), before.end(), p) == 0)
                added.push_back(p);
        EXPECT_EQ(added.size(), 1u) << "the refused rollback buffer should still be allocated";
        return added.size() == 1 ? added[0] : nullptr;
    }

    // Lets the library free the rollback buffers a failed case left with it, so a
    // later case doesn't retry pointers that releaseLive frees.
    void freeKeptRollbackBuffers()
    {
        arm();
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) == HIPBLAS_STATUS_SUCCESS)
            static_cast<void>(hipblasLtDestroy(handle));
    }

    // The next hipblasLtCreate frees the kept buffer before it allocates its own.
    // HIP can hand the same address to the new allocation, so the case checks the
    // frees the library made rather than which addresses are live.
    TEST(HandleFaults_CreateRollback, RefusedFreeRetriedByNextCreate)
    {
        state            = State{};
        void* const kept = refuseRollbackFree();
        if(kept == nullptr)
            return;
        arm();
        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.freed, std::vector<void*>{kept})
            << "the next create should free the refused rollback buffer, and nothing else";
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // The next hipblasLtDestroy of another handle frees it too.
    TEST(HandleFaults_CreateRollback, RefusedFreeRetriedByNextDestroy)
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return;
        void* const kept = refuseRollbackFree();
        if(kept == nullptr)
        {
            static_cast<void>(hipblasLtDestroy(handle));
            return;
        }
        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.freed.begin(), state.freed.end(), kept), 1)
            << "the next destroy should free the refused rollback buffer";
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) left";
        releaseLive();
    }

    // The library keeps up to 32 refused rollback buffers, as hipblaslt.h says.
    // One more is logged and leaked instead of replacing a kept one, every retry
    // in between keeps all of them, and the next create frees exactly the 32.
    TEST(HandleFaults_CreateRollback, FullTableLeaksOnlyTheExtraBuffer)
    {
        constexpr size_t kSlots = 32;
        state                   = State{};
        std::vector<void*> kept;
        for(size_t i = 0; i <= kSlots; ++i)
        {
            void* const buffer = refuseRollbackFree();
            if(buffer == nullptr)
            {
                freeKeptRollbackBuffers();
                releaseLive();
                return;
            }
            kept.push_back(buffer);
        }
        void* const extra = kept.back();
        kept.pop_back();
        arm();
        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        std::vector<void*> freed = state.freed;
        std::sort(freed.begin(), freed.end());
        std::sort(kept.begin(), kept.end());
        EXPECT_EQ(freed, kept) << "the next create should free the 32 kept buffers, and only them";
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.live, std::vector<void*>{extra})
            << "only the buffer that didn't fit should be left allocated";
        releaseLive();
    }

    // Two threads that retry at once free different kept buffers, at the same
    // time, and neither frees a buffer twice. Each free waits inside hipFree until
    // the other thread's free has started, so a retry that held a lock across
    // hipFree, or freed a buffer without claiming it first, fails here.
    TEST(HandleFaults_CreateRollback, ConcurrentRetriesFreeEachBufferOnce)
    {
        state              = State{};
        void* const first  = refuseRollbackFree();
        void* const second = first == nullptr ? nullptr : refuseRollbackFree();
        if(second == nullptr)
        {
            freeKeptRollbackBuffers();
            releaseLive();
            return;
        }
        arm();
        {
            std::lock_guard<std::mutex> lock(rendezvous.mutex);
            rendezvous.buffers  = {first, second};
            rendezvous.frees    = {};
            rendezvous.arrivals = 0;
            rendezvous.parties  = 2;
            rendezvous.timedOut = false;
        }
        rendezvous.on                 = true;
        hipblasLtHandle_t other       = nullptr;
        hipblasStatus_t   otherStatus = HIPBLAS_STATUS_SUCCESS;
        std::thread       thread([&] { otherStatus = hipblasLtCreate(&other); });
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        thread.join();
        rendezvous.on = false;

        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(otherStatus, HIPBLAS_STATUS_SUCCESS);
        EXPECT_FALSE(rendezvous.timedOut) << "the two retries never freed at the same time";
        EXPECT_EQ(rendezvous.frees[first], 1);
        EXPECT_EQ(rendezvous.frees[second], 1);
        // The other thread's free isn't recorded in `live`.
        for(void* p : {first, second})
            state.live.erase(std::remove(state.live.begin(), state.live.end(), p),
                             state.live.end());
        if(otherStatus == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(other), HIPBLAS_STATUS_SUCCESS);
        if(status == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    TEST(HandleFaults_CreateOptional, FailedMirrorAllocationKeepsDeviceCheck)
    {
        ASSERT_EQ(setenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST", "1", 1), 0);
        state = State{};
        arm({"hipHostMalloc", 1, hipErrorMemoryAllocation});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(unsetenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST"), 0);

        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_NE(handle, nullptr);
        EXPECT_EQ(state.live.size(), kHandleBuffers);
        if(status == HIPBLAS_STATUS_SUCCESS && handle)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty());
        releaseLive();
    }

    // A NULL argument returns INVALID_VALUE and makes no HIP call. Destroying NULL
    // doesn't retry kept rollback frees either; the next create does.
    TEST(HandleFaults_Arguments, NullHandleReturnsInvalidValue)
    {
        state = State{};
        arm();
        state.active = true;
        EXPECT_EQ(hipblasLtCreate(nullptr), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_TRUE(state.calls.empty()) << "create(NULL) made a HIP call";
        void* const kept = refuseRollbackFree();
        if(kept == nullptr)
            return;
        arm();
        EXPECT_EQ(hipblasLtDestroy(nullptr), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_TRUE(state.freed.empty()) << "destroy(NULL) retried a kept rollback free";
        hipblasLtHandle_t handle = nullptr;
        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.freed, std::vector<void*>{kept});
        if(handle != nullptr)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // A failed create sets *handle to NULL, whatever it held before.
    TEST(HandleFaults_Arguments, FailedCreateClearsHandle)
    {
        state = State{};
        arm({"hipMalloc", 1, hipErrorMemoryAllocation});
        state.active             = true;
        int               stale  = 0;
        hipblasLtHandle_t handle = reinterpret_cast<hipblasLtHandle_t>(&stale);
        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_ALLOC_FAILED);
        EXPECT_EQ(handle, nullptr);
        releaseLive();
    }

    // A rollback free that fails for a reason other than a capture leaks the
    // buffer, logged, and the next create doesn't retry it.
    TEST(HandleFaults_CreateRollback, OtherFreeErrorLeaksBuffer)
    {
        state = State{};
        arm({"hipMalloc", 2, hipErrorMemoryAllocation}, {"hipFree", 1, hipErrorInvalidValue});
        state.active                   = true;
        hipblasLtHandle_t failedHandle = nullptr;
        EXPECT_EQ(hipblasLtCreate(&failedHandle), HIPBLAS_STATUS_ALLOC_FAILED);
        EXPECT_EQ(state.injected, 2);
        ASSERT_EQ(state.live.size(), 1u) << "the Synchronizer should be left allocated";
        void* const leaked = state.live[0];
        arm();
        hipblasLtHandle_t handle = nullptr;
        EXPECT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.freed.begin(), state.freed.end(), leaked), 0)
            << "a buffer whose free failed for another reason was kept for a retry";
        if(handle != nullptr)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        releaseLive();
    }

    // A retry whose free fails for a reason other than a capture drops the buffer,
    // logged, so the next call doesn't retry it again.
    TEST(HandleFaults_CreateRollback, RetryOtherErrorDropsEntry)
    {
        state            = State{};
        void* const kept = refuseRollbackFree();
        if(kept == nullptr)
            return;
        arm({"hipFree", 1, hipErrorInvalidValue});
        hipblasLtHandle_t first = nullptr;
        EXPECT_EQ(hipblasLtCreate(&first), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.injected, 1) << "the retry's free was never made";
        arm();
        hipblasLtHandle_t second = nullptr;
        EXPECT_EQ(hipblasLtCreate(&second), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.freed.begin(), state.freed.end(), kept), 0)
            << "the dropped buffer was retried again";
        for(hipblasLtHandle_t h : {first, second})
            if(h != nullptr)
                EXPECT_EQ(hipblasLtDestroy(h), HIPBLAS_STATUS_SUCCESS);
        releaseLive();
    }

    // A failed check-numerics flag allocation turns scanning off and still
    // creates the handle.
    TEST(HandleFaults_CreateOptional, FailedFlagAllocationStillCreatesHandle)
    {
        state = State{};
        arm({"hipMalloc", 3, hipErrorMemoryAllocation});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.live.size(), kHandleBuffers - 1);
        if(status == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // The constructor frees the check-numerics flag when clearing it fails. If HIP
    // refuses that free, no handle owns the flag, so the library keeps it and the
    // next create frees it.
    TEST(HandleFaults_CreateOptional, RefusedFlagSetupFreeRetriedByNextCreate)
    {
        state = State{};
        arm({"hipMemset", 3, hipErrorInvalidValue},
            {"hipFree", 1, hipErrorStreamCaptureUnsupported});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS) << "the handle should work without scanning";
        EXPECT_EQ(state.injected, 2);
        void* const flag
            = state.allocated.size() == kHandleBuffers ? state.allocated.back() : nullptr;
        EXPECT_NE(flag, nullptr) << "expected the flag to be allocated third";
        EXPECT_EQ(std::count(state.live.begin(), state.live.end(), flag), 1)
            << "the refused flag should still be allocated";
        arm();
        hipblasLtHandle_t next = nullptr;
        EXPECT_EQ(hipblasLtCreate(&next), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.freed.begin(), state.freed.end(), flag), 1)
            << "the next create should free the refused flag";
        for(hipblasLtHandle_t h : {handle, next})
            if(h != nullptr)
                EXPECT_EQ(hipblasLtDestroy(h), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // The same for the STOP_ON_FIRST host mirror, which the next create frees
    // with hipHostFree.
    TEST(HandleFaults_CreateOptional, RefusedMirrorSetupFreeRetriedByNextCreate)
    {
        ASSERT_EQ(setenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST", "1", 1), 0);
        state = State{};
        arm({"hipHostGetDevicePointer", 1, hipErrorInvalidValue},
            {"hipHostFree", 1, hipErrorStreamCaptureUnsupported});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(unsetenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST"), 0);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS) << "the handle should work without the mirror";
        EXPECT_EQ(state.injected, 2);
        void* const mirror = state.host.size() == 1 ? state.host[0] : nullptr;
        EXPECT_NE(mirror, nullptr) << "expected one pinned host buffer, the mirror";
        EXPECT_EQ(std::count(state.live.begin(), state.live.end(), mirror), 1)
            << "the refused mirror should still be allocated";
        arm();
        hipblasLtHandle_t next = nullptr;
        EXPECT_EQ(hipblasLtCreate(&next), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.hostFreed.begin(), state.hostFreed.end(), mirror), 1)
            << "the next create should free the refused mirror with hipHostFree";
        for(hipblasLtHandle_t h : {handle, next})
            if(h != nullptr)
                EXPECT_EQ(hipblasLtDestroy(h), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    TEST(HandleFaults_Destroy, NoFaultFreesEverything)
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return;
        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " device buffer(s) leaked";
        releaseLive();
    }

    struct DestroyCase
    {
        const char* name;
        int         nth;
    };

    // Frees are made in this order: Synchronizer, StreamKFlags, then the
    // check-numerics buffer, which rocblaslt_destroy frees just before it deletes
    // the handle.
    const auto kDestroyCases   = ::testing::Values(DestroyCase{"Synchronizer", 1},
                                                 DestroyCase{"StreamKFlags", 2},
                                                 DestroyCase{"CheckNumerics", 3});
    auto       destroyCaseName = [](const ::testing::TestParamInfo<DestroyCase>& info) {
        return std::string(info.param.name);
    };

    class HandleFaults_Destroy_Failed : public ::testing::TestWithParam<DestroyCase>
    {
    };

    // A free that fails for any reason other than a capture leaves only that
    // buffer allocated, frees the others, and destroys the handle. The
    // check-numerics buffer being freed shows rocblaslt_destroy reached its delete
    // step; LeakSanitizer in the ASAN lanes reports a host handle that wasn't
    // deleted.
    TEST_P(HandleFaults_Destroy_Failed, LeavesOnlyThatBufferAndDestroysHandle)
    {
        const DestroyCase& c      = GetParam();
        hipblasLtHandle_t  handle = createTracked();
        if(handle == nullptr)
            return;
        void* const kept = state.allocated[c.nth - 1];
        arm({"hipFree", c.nth, hipErrorInvalidValue});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{kept})
            << "only the buffer whose free failed should stay allocated";
        releaseLive();
    }

    INSTANTIATE_TEST_SUITE_P(Fault, HandleFaults_Destroy_Failed, kDestroyCases, destroyCaseName);

    class HandleFaults_Destroy_Refused : public ::testing::TestWithParam<DestroyCase>
    {
    };

    // HIP refuses a free because a stream capture is in progress. The call returns
    // NOT_SUPPORTED, and the kept handle still owns that buffer and, since it was
    // not deleted, its check-numerics buffer. Destroying it again frees those
    // without freeing the others twice: a second hipFree of a freed buffer fails,
    // which would make the retry fail.
    TEST_P(HandleFaults_Destroy_Refused, KeepsHandleAndRetryFreesTheRest)
    {
        const DestroyCase& c      = GetParam();
        hipblasLtHandle_t  handle = createTracked();
        if(handle == nullptr)
            return;
        void* const kept = state.allocated[c.nth - 1];
        arm({"hipFree", c.nth, hipErrorStreamCaptureUnsupported});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 1);
        std::vector<void*> owned{kept};
        if(kept != state.allocated[2])
            owned.push_back(state.allocated[2]);
        EXPECT_EQ(state.live, owned)
            << "the handle should keep the refused buffer and its check-numerics buffer";

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " device buffer(s) leaked";
        releaseLive();
    }

    INSTANTIATE_TEST_SUITE_P(Fault, HandleFaults_Destroy_Refused, kDestroyCases, destroyCaseName);

    // A capture refusal keeps the handle even when another free in the same call
    // failed for a different reason, and the kept handle still owns that buffer.
    // Starts a handle with the Synchronizer refused and StreamKFlags failed.
    hipblasLtHandle_t keptAfterMixedFailure()
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return nullptr;
        arm({"hipFree", 1, hipErrorStreamCaptureUnsupported}, {"hipFree", 2, hipErrorInvalidValue});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return nullptr;
        EXPECT_EQ(state.injected, 2);
        EXPECT_EQ(state.live, state.allocated)
            << "the kept handle should still own every buffer it couldn't free";
        return handle;
    }

    // After the capture, the retry frees the buffer whose free failed for the
    // other reason too.
    TEST(HandleFaults_Destroy, RefusalKeepsBufferThatFailedOtherwise)
    {
        hipblasLtHandle_t handle = keptAfterMixedFailure();
        if(handle == nullptr)
            return;
        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " device buffer(s) leaked";
        releaseLive();
    }

    // If that buffer fails again for a reason other than a capture, the retry
    // returns the error, leaves only that buffer allocated, and destroys the handle.
    // Two non-capture failures in one destroy, one on a core buffer and one on
    // an optional buffer: the handle is destroyed, both buffers leak, and the
    // first failure (the Synchronizer's) gives the status.
    TEST(HandleFaults_Destroy, FirstFailureGivesStatus)
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return;
        void* const sync = state.allocated[0];
        void* const flag = state.allocated[kHandleBuffers - 1];
        arm({"hipFree", 1, hipErrorInvalidValue}, {"hipFree", 3, hipErrorMemoryAllocation});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_INTERNAL_ERROR)
            << "the Synchronizer's error should win over the flag's ALLOC_FAILED";
        EXPECT_EQ(state.injected, 2);
        EXPECT_EQ(state.live, (std::vector<void*>{sync, flag}));
        releaseLive();
    }

    TEST(HandleFaults_Destroy, RetryOtherFailureDestroysHandle)
    {
        hipblasLtHandle_t handle = keptAfterMixedFailure();
        if(handle == nullptr)
            return;
        void* const sk = state.allocated[1];
        arm({"hipFree", 2, hipErrorInvalidValue});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{sk})
            << "only the buffer whose free failed again should stay allocated";
        releaseLive();
    }

    // With HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST=1 the handle also owns a pinned
    // host mirror of the check-numerics buffer, which it frees with hipHostFree just
    // before the device buffer.
    hipblasLtHandle_t createTrackedWithMirror()
    {
        EXPECT_EQ(setenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST", "1", 1), 0);
        hipblasLtHandle_t handle = createTracked(kHandleBuffers + 1);
        EXPECT_EQ(unsetenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST"), 0);
        return handle;
    }

    // HIP refuses the mirror's free for a capture and then frees the device buffer
    // after it. The call still returns NOT_SUPPORTED, the kept handle still owns
    // the mirror, and the retry frees it without freeing the device buffer twice.
    TEST(HandleFaults_Destroy, MirrorRefusalKeepsHandleAndRetryFreesIt)
    {
        hipblasLtHandle_t handle = createTrackedWithMirror();
        if(handle == nullptr)
            return;
        void* const mirror = state.allocated[kHandleBuffers];
        arm({"hipHostFree", 1, hipErrorStreamCaptureUnsupported});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{mirror})
            << "the kept handle should still own only the host mirror";

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // Any other failure of the mirror's free returns the error, leaves only the
    // mirror allocated, and destroys the handle.
    TEST(HandleFaults_Destroy, MirrorFailureDestroysHandle)
    {
        hipblasLtHandle_t handle = createTrackedWithMirror();
        if(handle == nullptr)
            return;
        void* const mirror = state.allocated[kHandleBuffers];
        arm({"hipHostFree", 1, hipErrorInvalidValue});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{mirror});
        releaseLive();
    }

    // The teardown drain reads the check-numerics flag before freeing it. If that
    // read fails, for example during a capture, and the flag's free is refused,
    // the retry must read the flag again instead of dropping its result. The flag
    // is set nonzero, as the scanner sets it on a NaN.
    TEST(HandleFaults_Destroy, DrainRetriedAfterFailedRead)
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return;
        void* const flag = state.allocated[2];
        state.active     = false;
        ASSERT_EQ(hipMemset(flag, 1, sizeof(uint32_t)), hipSuccess);
        arm({"hipMemcpy", 1, hipErrorStreamCaptureUnsupported},
            {"hipFree", 3, hipErrorStreamCaptureUnsupported});
        state.active = true;
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 2);
        EXPECT_EQ(state.live, std::vector<void*>{flag});

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.calls["hipMemcpy"], 1) << "the retry should read the flag again";
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // The same refusal from HIP itself, during a real global-mode capture. After
    // the capture ends, the second destroy must leave nothing allocated, which is
    // what HandleCreateErrors.smoke_CreateAndDestroyDuringCaptureReturnStatus
    // relies on under LeakSanitizer.
    TEST(HandleFaults_Destroy, RealCaptureRefusalKeepsHandle)
    {
        hipblasLtHandle_t handle = createTracked();
        if(handle == nullptr)
            return;
        state.active       = false;
        void*       probe  = nullptr;
        hipStream_t stream = nullptr;
        ASSERT_EQ(hipMalloc(&probe, 256), hipSuccess);
        ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
        arm();
        state.active           = true;
        const auto destroyed   = hipblasLtDestroy(handle);
        state.active           = false;
        const bool freeAllowed = hipFree(probe) == hipSuccess;
        hipGraph_t graph       = nullptr;
        static_cast<void>(hipStreamEndCapture(stream, &graph));
        if(graph != nullptr)
            static_cast<void>(hipGraphDestroy(graph));
        static_cast<void>(hipGetLastError());
        static_cast<void>(hipStreamDestroy(stream));
        if(!freeAllowed)
            static_cast<void>(hipFree(probe));
        if(freeAllowed)
        {
            if(destroyed == HIPBLAS_STATUS_NOT_SUPPORTED)
                static_cast<void>(hipblasLtDestroy(handle));
            releaseLive();
            GTEST_SKIP() << "this HIP runtime allows hipFree during global capture";
        }

        EXPECT_EQ(destroyed, HIPBLAS_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(state.live, state.allocated) << "HIP should have refused every free";
        if(destroyed == HIPBLAS_STATUS_NOT_SUPPORTED)
        {
            state.active = true;
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
            state.active = false;
        }
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " device buffer(s) leaked";
        releaseLive();
    }

    // Runs this binary again with `assignments` added to the environment, after
    // dropping the GTEST_ variables and any variable starting with one of
    // `dropped`, and with `filter` as its gtest filter. Returns whether it passed.
    bool passesInChild(std::vector<std::string>        assignments,
                       const std::vector<std::string>& dropped,
                       std::string                     filter)
    {
        std::vector<char*> envp;
        for(std::string& a : assignments)
            envp.push_back(a.data());
        for(char** entry = environ; *entry != nullptr; ++entry)
        {
            bool keep = std::strncmp(*entry, "GTEST_", 6) != 0;
            for(const std::string& prefix : dropped)
                keep = keep && std::strncmp(*entry, prefix.c_str(), prefix.size()) != 0;
            if(keep)
                envp.push_back(*entry);
        }
        envp.push_back(nullptr);
        filter             = "--gtest_filter=" + filter;
        char        self[] = "/proc/self/exe";
        char* const argv[] = {self, filter.data(), nullptr};
        pid_t       pid    = -1;
        if(posix_spawn(&pid, self, nullptr, nullptr, argv, envp.data()) != 0)
        {
            ADD_FAILURE() << "couldn't run a copy of this binary";
            return false;
        }
        // Well under hipblaslt-test's 120 s for the whole helper, so a hung child
        // fails this case instead of stalling the run. A copy started by another
        // copy gets less time than its parent, so the inner one times out first.
        const bool nested = std::getenv(kLogChildMarker) != nullptr
                            || std::getenv(kAdaptiveChildMarker) != nullptr;
        const int  limit    = nested ? 45 : 60;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(limit);
        int        status   = 0;
        pid_t      done     = 0;
        while((done = waitpid(pid, &status, WNOHANG)) == 0
              && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if(done == 0)
        {
            kill(pid, SIGKILL);
            static_cast<void>(waitpid(pid, &status, 0));
            ADD_FAILURE() << "a copy of this binary didn't finish within " << limit
                          << " s and was killed";
            return false;
        }
        return done == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    // Reruns every other case in a copy of this binary that logs at the API level
    // to /dev/full, where each log write throws. The statuses and the buffers left
    // allocated must be the same as with logging off. The adaptive SM cases run
    // there too, in their own child, which keeps the logging variables.
    TEST(HandleFaults_Logging, ThrowingLogLeavesOutcomesUnchanged)
    {
        if(std::getenv(kLogChildMarker) != nullptr)
            GTEST_SKIP() << "already running with throwing logging";
        EXPECT_TRUE(passesInChild({std::string(kLogChildMarker) + "=1",
                                   "HIPBLASLT_LOG_LEVEL=5",
                                   "HIPBLASLT_LOG_FILE=/dev/full"},
                                  {"HIPBLASLT_LOG_"},
                                  "-HandleFaults_Logging.*"))
            << "the cases failed with every log write throwing; their output is above";
    }

    bool outsideAdaptiveChild()
    {
        return std::getenv(kAdaptiveChildMarker) == nullptr;
    }

    // The library reads HIPBLASLT_ADAPTIVE_SM_COUNT once per process, so the cases
    // for the adaptive SM controller's pinned probe buffer run in a copy of this
    // binary with it set. main() clears it everywhere else. Outside the throwing-log
    // run the copy also drops inherited logging variables, so the adaptive SM log
    // goes to stderr, where FailedSetupFreeIsLogged reads it.
    TEST(HandleFaults_AdaptiveSm, ProbeCasesPassInChild)
    {
        if(!outsideAdaptiveChild())
            GTEST_SKIP() << "already running with HIPBLASLT_ADAPTIVE_SM_COUNT=1";
        std::vector<std::string> dropped = {"HIPBLASLT_ADAPTIVE_SM_"};
        if(std::getenv(kLogChildMarker) == nullptr)
            dropped.push_back("HIPBLASLT_LOG_");
        EXPECT_TRUE(passesInChild(
            {std::string(kAdaptiveChildMarker) + "=1", "HIPBLASLT_ADAPTIVE_SM_COUNT=1"},
            dropped,
            "HandleFaults_AdaptiveSmProbe.*"))
            << "the adaptive SM probe cases failed; their output is above";
    }

    // With HIPBLASLT_ADAPTIVE_SM_COUNT=1 the handle also owns the controller's
    // pinned probe buffer, allocated before the check-numerics flag and freed
    // after it.
    hipblasLtHandle_t createTrackedWithProbe(size_t buffers = kHandleBuffers + 1)
    {
        hipblasLtHandle_t handle = createTracked(buffers);
        if(handle != nullptr && state.host.size() != 1)
        {
            ADD_FAILURE() << "expected one pinned host buffer, the probe";
            static_cast<void>(hipblasLtDestroy(handle));
            releaseLive();
            return nullptr;
        }
        return handle;
    }

    // HIP refuses the probe's free for a capture. Destroy returns NOT_SUPPORTED and
    // keeps the handle, which still owns the probe, and the retry frees it.
    TEST(HandleFaults_AdaptiveSmProbe, RefusedFreeKeepsHandle)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        hipblasLtHandle_t handle = createTrackedWithProbe();
        if(handle == nullptr)
            return;
        void* const probe = state.host[0];
        arm({"hipHostFree", 1, hipErrorStreamCaptureUnsupported});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{probe})
            << "only the probe should be left, owned by the kept handle";

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // Any other failure to free the probe destroys the handle, leaves only the
    // probe allocated, and returns the error.
    TEST(HandleFaults_AdaptiveSmProbe, FailedFreeDestroysHandle)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        hipblasLtHandle_t handle = createTrackedWithProbe();
        if(handle == nullptr)
            return;
        void* const probe = state.host[0];
        arm({"hipHostFree", 1, hipErrorInvalidValue});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{probe})
            << "only the probe, whose free failed, should stay allocated";
        releaseLive();
    }

    // A capture refusal on the check-numerics flag keeps the handle, so it also
    // keeps the probe whose free failed for another reason in the same call, and
    // the retry frees both.
    TEST(HandleFaults_AdaptiveSmProbe, RefusalKeepsProbeThatFailedOtherwise)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        hipblasLtHandle_t handle = createTrackedWithProbe();
        if(handle == nullptr)
            return;
        void* const probe = state.host[0];
        void* const flag  = state.allocated.back();
        arm({"hipFree", 3, hipErrorStreamCaptureUnsupported},
            {"hipHostFree", 1, hipErrorInvalidValue});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 2);
        EXPECT_EQ(state.live, (std::vector<void*>{probe, flag}))
            << "the kept handle should still own the flag and the probe";

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // A handle can own the probe without the check-numerics flag. A refused probe
    // free must keep that handle too.
    TEST(HandleFaults_AdaptiveSmProbe, ProbeOnlyRefusedFreeKeepsHandle)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        ASSERT_EQ(unsetenv("HIPBLASLT_CHECK_NUMERICS"), 0);
        // The Synchronizer, StreamKFlags and the probe.
        hipblasLtHandle_t handle = createTrackedWithProbe(kHandleBuffers);
        EXPECT_EQ(setenv("HIPBLASLT_CHECK_NUMERICS", "1", 1), 0);
        if(handle == nullptr)
            return;
        void* const probe = state.host[0];
        arm({"hipHostFree", 1, hipErrorStreamCaptureUnsupported});
        if(!keptForRetry(hipblasLtDestroy(handle)))
            return;
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(state.live, std::vector<void*>{probe})
            << "only the probe should be left, owned by the kept handle";

        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // Setting up the controller can fail after the probe is allocated. If HIP
    // then refuses the probe's free, no handle can own it, so the library keeps it
    // and the next hipblasLtCreate frees it with hipHostFree.
    TEST(HandleFaults_AdaptiveSmProbe, RefusedSetupFreeRetriedByNextCreate)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        state = State{};
        arm({"hipHostGetDevicePointer", 1, hipErrorInvalidValue},
            {"hipHostFree", 1, hipErrorStreamCaptureUnsupported});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS)
            << "the handle should work without the controller";
        EXPECT_EQ(state.injected, 2);
        void* const probe = state.host.size() == 1 ? state.host[0] : nullptr;
        EXPECT_NE(probe, nullptr) << "expected one pinned host buffer, the probe";
        EXPECT_EQ(std::count(state.live.begin(), state.live.end(), probe), 1)
            << "the refused probe should still be allocated";

        arm();
        hipblasLtHandle_t next = nullptr;
        EXPECT_EQ(hipblasLtCreate(&next), HIPBLAS_STATUS_SUCCESS);
        // HIP's hipFree also frees pinned host memory, so check the call used.
        EXPECT_EQ(std::count(state.hostFreed.begin(), state.hostFreed.end(), probe), 1)
            << "the next create should free the refused probe with hipHostFree";
        if(next != nullptr)
            EXPECT_EQ(hipblasLtDestroy(next), HIPBLAS_STATUS_SUCCESS);
        if(status == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }

    // A failed probe allocation turns the controller off and still creates the
    // handle, even when the controller's log write throws (in the /dev/full run).
    // Captures what the library writes to stderr, where the adaptive SM log goes
    // without HIPBLASLT_LOG_FILE, while `body` runs.
    template <class Body>
    std::string captureStderr(Body body)
    {
        char      path[] = "/tmp/hipblaslt-handle-faults-XXXXXX";
        const int fd     = mkstemp(path);
        if(fd < 0)
        {
            ADD_FAILURE() << "mkstemp failed";
            body();
            return {};
        }
        std::cerr.flush();
        const int saved = dup(STDERR_FILENO);
        dup2(fd, STDERR_FILENO);
        body();
        std::cerr.flush();
        dup2(saved, STDERR_FILENO);
        close(saved);
        std::string text;
        char        buffer[4096];
        lseek(fd, 0, SEEK_SET);
        for(ssize_t n; (n = read(fd, buffer, sizeof(buffer))) > 0;)
            text.append(buffer, size_t(n));
        close(fd);
        unlink(path);
        return text;
    }

    // Controller setup fails after the probe allocation, and the probe's free
    // fails for a reason other than a capture. The handle is still created, and
    // the probe leaks, logged as a leak: it isn't kept, so destroying the handle
    // (which retries kept buffers) leaves it allocated.
    TEST(HandleFaults_AdaptiveSmProbe, FailedSetupFreeIsLogged)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        state = State{};
        arm({"hipHostGetDevicePointer", 1, hipErrorInvalidValue},
            {"hipHostFree", 1, hipErrorInvalidValue});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        hipblasStatus_t   status = HIPBLAS_STATUS_NOT_INITIALIZED;
        const std::string log    = captureStderr([&] { status = hipblasLtCreate(&handle); });
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.injected, 2);
        void* const probe = state.host.size() == 1 ? state.host[0] : nullptr;
        EXPECT_NE(probe, nullptr) << "expected one pinned host buffer, the probe";
        if(std::getenv(kLogChildMarker) == nullptr)
        {
            EXPECT_NE(log.find("probe hipHostFree failed"), std::string::npos)
                << "the leaked probe wasn't logged; stderr was:\n"
                << log;
            EXPECT_NE(log.find("the probe leaks"), std::string::npos)
                << "the probe should be logged as leaked; stderr was:\n"
                << log;
        }
        if(status == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(std::count(state.live.begin(), state.live.end(), probe), 1)
            << "the leaked probe should still be allocated";
        EXPECT_EQ(std::count(state.hostFreed.begin(), state.hostFreed.end(), probe), 0)
            << "the leaked probe was kept and retried";
        releaseLive();
    }

    TEST(HandleFaults_AdaptiveSmProbe, FailedAllocationStillCreatesHandle)
    {
        if(outsideAdaptiveChild())
            GTEST_SKIP() << "runs from HandleFaults_AdaptiveSm.ProbeCasesPassInChild";
        state = State{};
        arm({"hipHostMalloc", 1, hipErrorMemoryAllocation});
        state.active             = true;
        hipblasLtHandle_t handle = nullptr;
        const auto        status = hipblasLtCreate(&handle);
        EXPECT_EQ(state.injected, 1);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state.live.size(), kHandleBuffers);
        if(status == HIPBLAS_STATUS_SUCCESS)
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(state.live.empty()) << state.live.size() << " buffer(s) leaked";
        releaseLive();
    }
} // namespace

int main(int argc, char** argv)
{
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    {
        std::fprintf(stderr, "hipblaslt-test-handle-faults: no visible device\n");
        return hipblaslt_handle_test_exit::kHelperNoDevice;
    }
    // The cases decide how many buffers a handle owns, so the parent's settings
    // must not add the STOP_ON_FIRST host mirror or the adaptive SM probe. Only the
    // mirror cases enable the first, and only the adaptive child the second.
    if(setenv("HIPBLASLT_CHECK_NUMERICS", "1", 1) != 0
       || unsetenv("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST") != 0
       || (std::getenv(kAdaptiveChildMarker) == nullptr
           && unsetenv("HIPBLASLT_ADAPTIVE_SM_COUNT") != 0))
        return EXIT_FAILURE;

    // The first handle in a process also sets up state that lasts for the
    // process, which would otherwise count toward the first case's calls.
    hipblasLtHandle_t warmup = nullptr;
    if(hipblasLtCreate(&warmup) != HIPBLAS_STATUS_SUCCESS
       || hipblasLtDestroy(warmup) != HIPBLAS_STATUS_SUCCESS)
    {
        std::fprintf(stderr,
                     "hipblaslt-test-handle-faults: create/destroy failed without faults\n");
        return EXIT_FAILURE;
    }

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

// The owner cases in hip_owner_faults_test.cpp drive the same interposer.
namespace hipblaslt_handle_faults
{
    void startRecording()
    {
        state        = State{};
        state.active = true;
    }

    // Makes the nth call to `call` from now fail with `error` (every call when nth
    // is 0), and restarts the call counts. A null `call` only restarts them.
    void failCall(const char* call, int nth, hipError_t error)
    {
        arm({call, nth, error, false, nth == 0});
    }

    int injectedFaults()
    {
        return state.injected;
    }

    int callCount(const char* call)
    {
        return state.calls[call];
    }

    bool isLive(const void* p)
    {
        return std::count(state.live.begin(), state.live.end(), p) != 0;
    }

    // Stops recording and frees the buffers still allocated.
    void stopRecording()
    {
        releaseLive();
    }

    // Applies the armed faults to a HIP call interposed in another file.
    hipError_t intercept(const char* call, hipError_t (*next)(void*), void* arg)
    {
        Outermost scope;
        if(hipError_t e = inject(scope, call); e != hipSuccess)
            return e;
        return next(arg);
    }
} // namespace hipblaslt_handle_faults
