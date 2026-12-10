// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// hipblaslt-test-handle-faults makes chosen HIP calls inside hipblasLtCreate and
// hipblasLtDestroy fail, and checks the status, the allocations left behind,
// HIP's last error and the current device. This executable defines the HIP
// functions below; a shared libhipblaslt binds to them ahead of libamdhip64's
// (ELF symbol interposition), so it builds only on Linux with a shared library,
// and stays out of hipblaslt-test, which runs it (see handle_lifecycle_gtest.cpp).

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    // The `occurrence`th call to `call` since arm() returns `error`.
    struct Fault
    {
        std::string call;
        int         occurrence;
        hipError_t  error;
    };

    struct Hit
    {
        std::string call;
        size_t      bytes;
    };

    struct State
    {
        bool                       armed = false;
        std::vector<Fault>         faults;
        std::map<std::string, int> calls;
        std::vector<Hit>           hits;
        std::vector<std::pair<void*, bool>>
                         live; // allocation, and whether it is pinned host memory
        hipError_t       lastError  = hipSuccess; // left by an injected failure
        int              fakeDevice = -1; // >= 0: hipGetDevice and hipSetDevice only track this
        std::vector<int> freeDevices; // the current device at each counted free
        std::vector<int> syncDevices; // ... and at each hipDeviceSynchronize
    };

    // Never destroyed: HIP can call these functions while the process exits.
    State& state()
    {
        static State* s = new State;
        return *s;
    }

    // main() calls this first, so it is the main thread. Only its calls count.
    std::thread::id testThread()
    {
        static const std::thread::id id = std::this_thread::get_id();
        return id;
    }

    thread_local int depth = 0;

    // Only the outermost call counts, so HIP calling its own exported functions doesn't.
    struct Scope
    {
        Scope()
        {
            ++depth;
        }
        ~Scope()
        {
            --depth;
        }
        bool onTestThread() const
        {
            return depth == 1 && std::this_thread::get_id() == testThread();
        }
        bool counts() const
        {
            return onTestThread() && state().armed;
        }
    };

    template <class Function>
    Function next(const char* name)
    {
        void* symbol = dlsym(RTLD_NEXT, name);
        if(symbol == nullptr)
            std::abort();
        return reinterpret_cast<Function>(symbol);
    }

    // The error to inject into this call, or hipSuccess to make the real call.
    hipError_t inject(const Scope& scope, const char* call, size_t bytes = 0)
    {
        if(!scope.counts())
            return hipSuccess;
        State&    s = state();
        const int n = ++s.calls[call];
        for(const Fault& fault : s.faults)
            if(fault.call == call && fault.occurrence == n)
            {
                s.hits.push_back({call, bytes});
                s.lastError = fault.error;
                return fault.error;
            }
        return hipSuccess;
    }

    void track(const Scope& scope, void* ptr, bool host)
    {
        if(scope.counts())
            state().live.emplace_back(ptr, host);
    }

    hipError_t
        freeTracked(const Scope& scope, const char* call, void* ptr, hipError_t (*real)(void*))
    {
        if(ptr != nullptr && scope.counts())
            state().freeDevices.push_back(state().fakeDevice);
        if(hipError_t e = ptr == nullptr ? hipSuccess : inject(scope, call); e != hipSuccess)
            return e;
        const hipError_t e = real(ptr);
        if(e == hipSuccess && scope.onTestThread())
        {
            auto& live = state().live;
            live.erase(std::remove_if(live.begin(),
                                      live.end(),
                                      [ptr](const auto& entry) { return entry.first == ptr; }),
                       live.end());
        }
        return e;
    }
} // namespace

extern "C" hipError_t hipMalloc(void** ptr, size_t size)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void**, size_t)>("hipMalloc");
    if(hipError_t e = inject(scope, "hipMalloc", size); e != hipSuccess)
        return e;
    const hipError_t e = real(ptr, size);
    if(e == hipSuccess)
        track(scope, *ptr, false);
    return e;
}

extern "C" hipError_t hipMemset(void* dst, int value, size_t size)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void*, int, size_t)>("hipMemset");
    if(hipError_t e = inject(scope, "hipMemset", size); e != hipSuccess)
        return e;
    return real(dst, value, size);
}

extern "C" hipError_t hipFree(void* ptr)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void*)>("hipFree");
    return freeTracked(scope, "hipFree", ptr, real);
}

extern "C" hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void**, size_t, unsigned int)>("hipHostMalloc");
    if(hipError_t e = inject(scope, "hipHostMalloc", size); e != hipSuccess)
        return e;
    const hipError_t e = real(ptr, size, flags);
    if(e == hipSuccess)
        track(scope, *ptr, true);
    return e;
}

extern "C" hipError_t hipHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void**, void*, unsigned int)>("hipHostGetDevicePointer");
    if(hipError_t e = inject(scope, "hipHostGetDevicePointer"); e != hipSuccess)
        return e;
    return real(devPtr, hostPtr, flags);
}

extern "C" hipError_t hipHostFree(void* ptr)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(void*)>("hipHostFree");
    return freeTracked(scope, "hipHostFree", ptr, real);
}

extern "C" hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(hipEvent_t*, unsigned)>("hipEventCreateWithFlags");
    if(hipError_t e = inject(scope, "hipEventCreateWithFlags"); e != hipSuccess)
        return e;
    return real(event, flags);
}

extern "C" hipError_t hipEventDestroy(hipEvent_t event)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(hipEvent_t)>("hipEventDestroy");
    if(hipError_t e = inject(scope, "hipEventDestroy"); e != hipSuccess)
    {
        static_cast<void>(real(event));
        return e;
    }
    return real(event);
}

extern "C" hipError_t hipGetDevice(int* device)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(int*)>("hipGetDevice");
    if(hipError_t e = inject(scope, "hipGetDevice"); e != hipSuccess)
        return e;
    if(scope.counts() && state().fakeDevice >= 0)
    {
        *device = state().fakeDevice;
        return hipSuccess;
    }
    return real(device);
}

extern "C" hipError_t hipSetDevice(int device)
{
    Scope       scope;
    static auto real = next<hipError_t (*)(int)>("hipSetDevice");
    if(scope.counts() && state().fakeDevice >= 0)
    {
        state().fakeDevice = device;
        return hipSuccess;
    }
    return real(device);
}

extern "C" hipError_t hipDeviceSynchronize()
{
    Scope       scope;
    static auto real = next<hipError_t (*)()>("hipDeviceSynchronize");
    if(scope.counts())
        state().syncDevices.push_back(state().fakeDevice);
    return real();
}

// Reports an injected failure the way HIP reports a real one.
extern "C" hipError_t hipGetLastError()
{
    Scope            scope;
    static auto      real = next<hipError_t (*)()>("hipGetLastError");
    const hipError_t e    = real();
    if(scope.onTestThread() && state().lastError != hipSuccess)
        return std::exchange(state().lastError, hipSuccess);
    return e;
}

namespace
{
    constexpr size_t kMiB = size_t(1) << 20;

    // Sets or unsets environment variables, and restores them when destroyed.
    class EnvGuard
    {
    public:
        void set(const char* name, const char* value)
        {
            const char* old = std::getenv(name);
            m_saved.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
            if(value)
                setenv(name, value, 1);
            else
                unsetenv(name);
        }

        ~EnvGuard()
        {
            for(auto it = m_saved.rbegin(); it != m_saved.rend(); ++it)
                if(it->second)
                    setenv(it->first.c_str(), it->second->c_str(), 1);
                else
                    unsetenv(it->first.c_str());
        }

    private:
        std::vector<std::pair<std::string, std::optional<std::string>>> m_saved;
    };

    class HandleFaults : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            // Read once per process, so every case sets the same values. The
            // adaptive SM probe gives each handle a pinned buffer and 64 events.
            env.set("HIPBLASLT_ADAPTIVE_SM_COUNT", "1");
            env.set("HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE", nullptr);
            env.set("HIPBLASLT_ADAPTIVE_SM_COUNT_LOG", nullptr);
            env.set("HIPBLASLT_LOG_LEVEL", nullptr);
            env.set("HIPBLASLT_LOG_MASK", nullptr);
            env.set("HIPBLASLT_LOG_FILE", nullptr);
            // Read by each handle.
            checkNumerics(false);
            state() = State{};
            static_cast<void>(hipGetLastError());
        }

        void TearDown() override
        {
            State& s     = state();
            s.armed      = false;
            s.fakeDevice = -1;
            s.lastError  = hipSuccess;
            for(const auto& [ptr, host] : std::vector<std::pair<void*, bool>>(s.live))
                static_cast<void>(host ? hipHostFree(ptr) : hipFree(ptr));
            s.live.clear();
            static_cast<void>(hipGetLastError());
        }

        // The check-numerics flag, and with it its host mirror.
        void checkNumerics(bool on)
        {
            env.set("HIPBLASLT_CHECK_NUMERICS", on ? "1" : nullptr);
            env.set("HIPBLASLT_CHECK_NUMERICS_STOP_ON_FIRST", on ? "1" : nullptr);
        }

        static void arm(std::vector<Fault> faults = {})
        {
            State& s = state();
            s.faults = std::move(faults);
            s.calls.clear();
            s.hits.clear();
            s.freeDevices.clear();
            s.syncDevices.clear();
            s.lastError = hipSuccess;
            s.armed     = true;
        }

        static void disarm()
        {
            state().armed = false;
        }

        // A handle with every allocation tracked.
        static hipblasLtHandle_t createTracked()
        {
            arm();
            hipblasLtHandle_t handle = nullptr;
            const auto        status = hipblasLtCreate(&handle);
            disarm();
            EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
            return status == HIPBLAS_STATUS_SUCCESS ? handle : nullptr;
        }

        EnvGuard env;
    };

    // Fails each call hipblasLtCreate makes in turn. A failed required step must
    // return a status with *handle NULL and nothing left allocated; a failed
    // optional feature must leave a working handle and no HIP error behind.
    TEST_F(HandleFaults, CreateFailuresReturnStatusAndLeaveNothing)
    {
        // hipGetDevice is the first call; later ones are the owners' device guards.
        const std::vector<std::pair<const char*, bool>> calls = {{"hipGetDevice", false},
                                                                 {"hipMalloc", true},
                                                                 {"hipMemset", true},
                                                                 {"hipHostMalloc", true},
                                                                 {"hipHostGetDevicePointer", true},
                                                                 {"hipEventCreateWithFlags", true}};
        for(const bool numerics : {false, true})
        {
            checkNumerics(numerics);
            for(const auto& [call, every] : calls)
                for(int n = 1;; ++n)
                {
                    SCOPED_TRACE(std::string(call) + " #" + std::to_string(n)
                                 + (numerics ? " with check-numerics" : ""));
                    arm({{call, n, hipErrorOutOfMemory}});
                    hipblasLtHandle_t handle = reinterpret_cast<hipblasLtHandle_t>(&n);
                    const auto        status = hipblasLtCreate(&handle);
                    disarm();
                    const std::vector<Hit> hits = state().hits;
                    if(hits.empty())
                    {
                        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
                        EXPECT_EQ(hipGetLastError(), hipSuccess);
                        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
                        EXPECT_EQ(hipGetLastError(), hipSuccess);
                        EXPECT_TRUE(state().live.empty());
                        break;
                    }
                    // The flag tables are tens of MiB; every optional buffer is a few bytes.
                    const bool required
                        = std::string(call) == "hipGetDevice" || hits[0].bytes >= kMiB;
                    if(required)
                    {
                        EXPECT_EQ(status, HIPBLAS_STATUS_ALLOC_FAILED);
                        EXPECT_EQ(handle, nullptr);
                        EXPECT_TRUE(state().live.empty()) << state().live.size() << " leaked";
                        static_cast<void>(hipGetLastError());
                    }
                    else
                    {
                        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
                        EXPECT_EQ(hipGetLastError(), hipSuccess);
                        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
                        EXPECT_TRUE(state().live.empty()) << state().live.size() << " leaked";
                    }
                    if(!every || HasFatalFailure())
                        break;
                }
        }
    }

    // Fails each free in hipblasLtDestroy in turn: the status is that failure's,
    // every other buffer is freed, HIP's last error is clear, and the handle is
    // gone (LeakSanitizer checks the handle object itself in the ASAN lanes).
    TEST_F(HandleFaults, DestroyAlwaysConsumesTheHandle)
    {
        checkNumerics(true);
        for(const char* call : {"hipFree", "hipHostFree"})
            for(int n = 1;; ++n)
            {
                SCOPED_TRACE(std::string(call) + " #" + std::to_string(n));
                hipblasLtHandle_t handle = createTracked();
                ASSERT_NE(handle, nullptr);
                const size_t buffers = state().live.size();
                arm({{call, n, hipErrorInvalidValue}});
                const auto status = hipblasLtDestroy(handle);
                disarm();
                if(state().hits.empty())
                {
                    EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
                    EXPECT_TRUE(state().live.empty());
                    break;
                }
                EXPECT_EQ(status, HIPBLAS_STATUS_INTERNAL_ERROR);
                EXPECT_EQ(state().live.size(), 1u) << "of " << buffers;
                EXPECT_EQ(hipGetLastError(), hipSuccess);
                TearDown();
            }
    }

    // With two frees failing, destroy reports the one it released first: the
    // adaptive probe, then StreamKFlags, then the Synchronizer.
    TEST_F(HandleFaults, DestroyReturnsTheFirstError)
    {
        const std::vector<std::pair<std::vector<Fault>, hipblasStatus_t>> cases
            = {{{{"hipFree", 1, hipErrorInvalidDevicePointer}, {"hipFree", 2, hipErrorOutOfMemory}},
                HIPBLAS_STATUS_INVALID_VALUE},
               {{{"hipFree", 1, hipErrorOutOfMemory}, {"hipFree", 2, hipErrorInvalidDevicePointer}},
                HIPBLAS_STATUS_ALLOC_FAILED},
               {{{"hipHostFree", 1, hipErrorOutOfMemory}, {"hipFree", 1, hipErrorInvalidValue}},
                HIPBLAS_STATUS_ALLOC_FAILED}};
        for(const auto& [faults, expected] : cases)
        {
            hipblasLtHandle_t handle = createTracked();
            ASSERT_NE(handle, nullptr);
            arm(faults);
            EXPECT_EQ(hipblasLtDestroy(handle), expected);
            disarm();
            EXPECT_EQ(state().hits.size(), 2u);
            EXPECT_EQ(state().live.size(), 2u);
            TearDown();
        }
    }

    // hipGetDevice reports device 7 while hipblasLtDestroy runs; the handle's
    // device is 0. Every free, and the check-numerics drain's sync, must run
    // on device 0, and device 7 must be current again afterwards.
    // hipblasLtCreate must not change the device.
    TEST_F(HandleFaults, DestroyFreesOnTheHandleDeviceAndRestoresTheCaller)
    {
        checkNumerics(true);
        int device = -1;
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        arm();
        state().fakeDevice       = device;
        hipblasLtHandle_t handle = nullptr;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state().fakeDevice, device);

        constexpr int kOther = 7;
        state().fakeDevice   = kOther;
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(state().fakeDevice, kOther);
        EXPECT_EQ(state().freeDevices.size(), 5u);
        for(int freedOn : state().freeDevices)
            EXPECT_EQ(freedOn, device);
        EXPECT_FALSE(state().syncDevices.empty());
        for(int syncedOn : state().syncDevices)
            EXPECT_EQ(syncedOn, device);
        disarm();
    }

    // Events hold no memory the status reports, so a failed hipEventDestroy
    // leaves destroy successful, with HIP's last error clear.
    TEST_F(HandleFaults, FailedEventDestroyLeavesNoHipError)
    {
        hipblasLtHandle_t handle = createTracked();
        ASSERT_NE(handle, nullptr);
        arm({{"hipEventDestroy", 1, hipErrorInvalidValue}});
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        disarm();
        EXPECT_EQ(state().hits.size(), 1u);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }

    // A failed free of a check-numerics buffer goes where the other
    // HIPBLASLT_CHECK_NUMERICS diagnostics go (stderr here), even with
    // HIPBLASLT_LOG_LEVEL unset.
    TEST_F(HandleFaults, CheckNumericsFreeFailureIsReportedOnItsSink)
    {
        checkNumerics(true);
        hipblasLtHandle_t handle = createTracked();
        ASSERT_NE(handle, nullptr);
        // hipHostFree #1 is the adaptive probe, #2 the check-numerics mirror.
        arm({{"hipHostFree", 2, hipErrorInvalidValue}});
        ::testing::internal::CaptureStderr();
        const auto        status = hipblasLtDestroy(handle);
        const std::string err    = ::testing::internal::GetCapturedStderr();
        disarm();
        EXPECT_EQ(status, HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_NE(err.find("[hipBLASLt CHECK_NUMERICS] could not free the check-numerics host "
                           "mirror (hipErrorInvalidValue)"),
                  std::string::npos)
            << err;
    }

    // A real global capture: HIP refuses the frees, so destroy returns a status,
    // deletes the handle and leaks the refused buffers. The case frees those
    // buffers itself once the capture has ended, so LeakSanitizer still checks
    // everything else, including that the handle object was deleted.
    TEST_F(HandleFaults, DestroyDuringCaptureConsumesTheHandle)
    {
        hipblasLtHandle_t handle = createTracked();
        ASSERT_NE(handle, nullptr);
        const size_t buffers = state().live.size();
        hipStream_t  stream  = nullptr;
        ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
        arm();
        const auto status = hipblasLtDestroy(handle);
        disarm();
        hipGraph_t graph = nullptr;
        static_cast<void>(hipStreamEndCapture(stream, &graph));
        if(graph != nullptr)
            static_cast<void>(hipGraphDestroy(graph));
        static_cast<void>(hipStreamDestroy(stream));
        static_cast<void>(hipGetLastError());
        if(status == HIPBLAS_STATUS_SUCCESS && state().live.empty())
            GTEST_SKIP() << "this HIP runtime allows hipFree during a global capture";
        EXPECT_EQ(status, HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_FALSE(state().live.empty());
        EXPECT_LE(state().live.size(), buffers);
    }

    // The logger reads HIPBLASLT_LOG_LEVEL once per process, so hipblaslt-test
    // runs this case on its own; disabled otherwise.
    class HandleErrorLog : public HandleFaults
    {
    };

    TEST_F(HandleErrorLog, DISABLED_FailedFreeIsNamed)
    {
        env.set("HIPBLASLT_LOG_LEVEL", "1");
        hipblasLtHandle_t handle = createTracked();
        ASSERT_NE(handle, nullptr);
        // hipFree #1 is StreamKFlags, #2 the Synchronizer.
        arm({{"hipFree", 2, hipErrorInvalidValue}});
        ::testing::internal::CaptureStderr();
        const auto        status = hipblasLtDestroy(handle);
        const std::string err    = ::testing::internal::GetCapturedStderr();
        disarm();
        EXPECT_EQ(status, HIPBLAS_STATUS_INTERNAL_ERROR);
        EXPECT_NE(err.find("Synchronizer hipErrorInvalidValue"), std::string::npos) << err;
    }

    // A log file that can't be written makes every log write throw; teardown
    // must still free everything and return. Run on its own, like HandleErrorLog.
    class HandleUnwritableLog : public HandleFaults
    {
    };

    TEST_F(HandleUnwritableLog, DISABLED_DestroyStillFreesEverything)
    {
        env.set("HIPBLASLT_LOG_LEVEL", "1");
        env.set("HIPBLASLT_LOG_FILE", "/dev/full");
        checkNumerics(true);
        hipblasLtHandle_t handle = createTracked();
        ASSERT_NE(handle, nullptr);
        arm();
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        disarm();
        EXPECT_TRUE(state().live.empty());
    }

    // Run by hipblaslt-test with HIP_VISIBLE_DEVICES=-1; disabled otherwise,
    // because a visible device makes creation succeed.
    TEST(HandleNoDevice, DISABLED_CreateReturnsStatus)
    {
        int devices = 0;
        ASSERT_FALSE(hipGetDeviceCount(&devices) == hipSuccess && devices > 0)
            << "HIP_VISIBLE_DEVICES=-1 did not hide the device";
        hipblasLtHandle_t handle = reinterpret_cast<hipblasLtHandle_t>(&devices);
        EXPECT_NE(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(handle, nullptr);
    }
} // namespace

int main(int argc, char** argv)
{
    static_cast<void>(testThread());
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
