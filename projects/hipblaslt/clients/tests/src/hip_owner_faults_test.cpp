// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Cases for the HIP resource owners in rocblaslt_hip_owner.hpp. They build into
// hipblaslt-test-handle-faults and use its interposer (handle_faults_test.cpp) to
// make an owner's free call fail and to see which buffers are still allocated.
// This file adds hipEventDestroy and hipModuleUnload to the interposed calls.
// The owners here report to Recorder instead of the library's log and retry
// table, which libhipblaslt doesn't export. They free through the same HIP calls.
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_hip_owner.hpp"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstdlib>
#include <ios>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Defined in handle_faults_test.cpp.
namespace hipblaslt_handle_faults
{
    void       startRecording();
    void       failCall(const char* call, int nth, hipError_t error);
    int        injectedFaults();
    int        callCount(const char* call);
    bool       isLive(const void* p);
    void       stopRecording();
    hipError_t intercept(const char* call, hipError_t (*next)(void*), void* arg);
} // namespace hipblaslt_handle_faults

namespace
{
    namespace faults = hipblaslt_handle_faults;
    using rocblaslt::hip::KeepOn;

    constexpr hipError_t kRefused = hipErrorStreamCaptureUnsupported;
    constexpr hipError_t kFailed  = hipErrorInvalidValue;

    // Events this file created that HIP hasn't destroyed, and the stand-in
    // modules it hasn't unloaded. HIP loads a module only from a code object,
    // which host-only tests don't have, so hipModuleUnload below unloads a
    // stand-in itself. Never destroyed, because HIP can call these functions at exit.
    struct Resources
    {
        std::mutex      mutex;
        std::set<void*> events;
        std::set<void*> modules;
    };
    Resources& resources = *new Resources;

    void track(std::set<void*>& set, void* p)
    {
        std::lock_guard<std::mutex> lock(resources.mutex);
        set.insert(p);
    }

    bool tracked(std::set<void*>& set, void* p)
    {
        std::lock_guard<std::mutex> lock(resources.mutex);
        return set.count(p) != 0;
    }

    bool untrack(std::set<void*>& set, void* p)
    {
        std::lock_guard<std::mutex> lock(resources.mutex);
        return set.erase(p) != 0;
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

extern "C" hipError_t hipEventDestroy(hipEvent_t event)
{
    return faults::intercept(
        "hipEventDestroy",
        [](void* e) {
            static auto      next   = real<hipError_t (*)(hipEvent_t)>("hipEventDestroy");
            const hipError_t result = next(static_cast<hipEvent_t>(e));
            if(result == hipSuccess)
                untrack(resources.events, e);
            return result;
        },
        event);
}

extern "C" hipError_t hipModuleUnload(hipModule_t module)
{
    return faults::intercept(
        "hipModuleUnload",
        [](void* m) {
            if(untrack(resources.modules, m))
                return hipSuccess;
            static auto next = real<hipError_t (*)(hipModule_t)>("hipModuleUnload");
            return next(static_cast<hipModule_t>(m));
        },
        module);
}

namespace
{
    // Stands in for the library's retry table and log.
    struct Recorder
    {
        struct Kept
        {
            void* buffer;
            bool  host;
        };
        struct Logged
        {
            std::string call;
            hipError_t  error;
            bool        kept;
        };

        static inline std::vector<Kept>   kept;
        static inline std::vector<Logged> logged;
        static inline bool                keepSucceeds = true;
        static inline bool                logThrows    = false;

        static bool keep(void* buffer, bool host) noexcept
        {
            kept.push_back({buffer, host});
            return keepSucceeds;
        }

        // Throws like the library's log stream does when it can't write.
        static void log(const char* call, hipError_t error, bool wasKept)
        {
            logged.push_back({call, error, wasKept});
            if(logThrows)
                throw std::ios_base::failure("log write failed");
        }

        static void reset()
        {
            kept.clear();
            logged.clear();
            keepSucceeds = true;
            logThrows    = false;
        }
    };

    template <typename T>
    constexpr bool kMoveOnly
        = std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>
          && !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T>
          && std::is_nothrow_destructible_v<T>;
    static_assert(kMoveOnly<rocblaslt::hip::DeviceBuffer>);
    static_assert(kMoveOnly<rocblaslt::hip::PinnedHostBuffer>);
    static_assert(kMoveOnly<rocblaslt::hip::Event>);
    static_assert(kMoveOnly<rocblaslt::hip::ModuleHandle>);
    static_assert(noexcept(std::declval<rocblaslt::hip::DeviceBuffer&>().release()));
    static_assert(noexcept(std::declval<rocblaslt::hip::PinnedHostBuffer&>().release()));

    // One kind of resource: its owner, the HIP call that frees it, whether the
    // retry table takes it when a destructor's free is refused, and how to make one.
    struct DeviceBufferKind
    {
        using Owner   = rocblaslt::hip::Owner<rocblaslt::hip::DeviceFree, Recorder>;
        using pointer = void*;
        static constexpr const char* name         = "DeviceBuffer";
        static constexpr const char* call         = "hipFree";
        static constexpr bool        retried      = true;
        static constexpr bool        host         = false;
        static constexpr bool        realResource = true;

        static pointer create()
        {
            void* p = nullptr;
            return hipMalloc(&p, 256) == hipSuccess ? p : nullptr;
        }
        static bool alive(pointer p)
        {
            return faults::isLive(p);
        }
    };

    struct PinnedHostBufferKind
    {
        using Owner                               = rocblaslt::hip::BasicPinnedHostBuffer<Recorder>;
        using pointer                             = void*;
        static constexpr const char* name         = "PinnedHostBuffer";
        static constexpr const char* call         = "hipHostFree";
        static constexpr bool        retried      = true;
        static constexpr bool        host         = true;
        static constexpr bool        realResource = true;

        // The flags the handle's pinned buffers use.
        static pointer create()
        {
            void* p = nullptr;
            return hipHostMalloc(&p, 4096, hipHostMallocMapped | hipHostMallocCoherent)
                           == hipSuccess
                       ? p
                       : nullptr;
        }
        static bool alive(pointer p)
        {
            return faults::isLive(p);
        }
    };

    struct EventKind
    {
        using Owner   = rocblaslt::hip::Owner<rocblaslt::hip::EventDestroy, Recorder>;
        using pointer = hipEvent_t;
        static constexpr const char* name         = "Event";
        static constexpr const char* call         = "hipEventDestroy";
        static constexpr bool        retried      = false;
        static constexpr bool        host         = false;
        static constexpr bool        realResource = true;

        static pointer create()
        {
            hipEvent_t e = nullptr;
            if(hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess)
                return nullptr;
            track(resources.events, e);
            return e;
        }
        static bool alive(pointer p)
        {
            return tracked(resources.events, p);
        }
    };

    struct ModuleHandleKind
    {
        using Owner   = rocblaslt::hip::Owner<rocblaslt::hip::ModuleUnload, Recorder>;
        using pointer = hipModule_t;
        static constexpr const char* name         = "ModuleHandle";
        static constexpr const char* call         = "hipModuleUnload";
        static constexpr bool        retried      = false;
        static constexpr bool        host         = false;
        static constexpr bool        realResource = false;

        // Distinct addresses that HIP never hands out as modules.
        static pointer create()
        {
            static char standIns[64];
            static int  next = 0;
            const auto  m    = reinterpret_cast<hipModule_t>(&standIns[next++ % 64]);
            track(resources.modules, m);
            return m;
        }
        static bool alive(pointer p)
        {
            return tracked(resources.modules, p);
        }
    };

    struct KindNames
    {
        template <typename Kind>
        static std::string GetName(int)
        {
            return Kind::name;
        }
    };

    // Records from SetUp on, and frees in TearDown what a case left allocated.
    class OwnerCase : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            Recorder::reset();
            faults::startRecording();
        }

        void TearDown() override
        {
            faults::stopRecording();
            std::vector<void*> events;
            {
                std::lock_guard<std::mutex> lock(resources.mutex);
                events.assign(resources.events.begin(), resources.events.end());
                resources.modules.clear();
            }
            for(void* e : events)
                static_cast<void>(hipEventDestroy(static_cast<hipEvent_t>(e)));
        }
    };

    template <typename Kind>
    class HandleFaults_Owner : public OwnerCase
    {
    protected:
        using Owner   = typename Kind::Owner;
        using pointer = typename Kind::pointer;

        // A new resource, with the call counts restarted.
        static pointer create()
        {
            const pointer p = Kind::create();
            faults::failCall(nullptr, 0, hipSuccess);
            return p;
        }

        // Calls to the HIP function that frees this kind of resource.
        static int frees()
        {
            return faults::callCount(Kind::call);
        }
    };

    using Kinds
        = ::testing::Types<DeviceBufferKind, PinnedHostBufferKind, EventKind, ModuleHandleKind>;
    TYPED_TEST_SUITE(HandleFaults_Owner, Kinds, KindNames);

    TYPED_TEST(HandleFaults_Owner, ReleaseFreesAndEmpties)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner owner(p);
        EXPECT_EQ(owner.release(), hipSuccess);
        EXPECT_FALSE(owner);
        EXPECT_EQ(owner.get(), nullptr);
        EXPECT_EQ(this->frees(), 1);
        EXPECT_FALSE(TypeParam::alive(p));
    }

    TYPED_TEST(HandleFaults_Owner, SecondReleaseCallsNothing)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner owner(p);
        EXPECT_EQ(owner.release(), hipSuccess);
        EXPECT_EQ(owner.release(), hipSuccess);
        typename TestFixture::Owner empty;
        EXPECT_EQ(empty.release(), hipSuccess);
        EXPECT_EQ(this->frees(), 1) << "an empty owner should not call HIP";
    }

    // The owner keeps a resource whose free HIP refused for a capture, and a
    // release after the capture frees it.
    TYPED_TEST(HandleFaults_Owner, RefusalKeepsOwnership)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner owner(p);
        faults::failCall(TypeParam::call, 1, kRefused);
        EXPECT_EQ(owner.release(), kRefused);
        EXPECT_EQ(owner.get(), p);
        EXPECT_TRUE(TypeParam::alive(p));

        EXPECT_EQ(owner.release(), hipSuccess);
        EXPECT_FALSE(owner);
        EXPECT_FALSE(TypeParam::alive(p));
        EXPECT_EQ(faults::injectedFaults(), 1);
        EXPECT_EQ(this->frees(), 2);
    }

    // Any other failure empties the owner and returns the error. The resource,
    // which HIP didn't free, is left leaked rather than freed again.
    TYPED_TEST(HandleFaults_Owner, OtherErrorEmptiesAndReports)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner owner(p);
        faults::failCall(TypeParam::call, 1, kFailed);
        EXPECT_EQ(owner.release(), kFailed);
        EXPECT_FALSE(owner);
        EXPECT_TRUE(TypeParam::alive(p));
        EXPECT_EQ(owner.release(), hipSuccess);
        EXPECT_EQ(this->frees(), 1);
    }

    TYPED_TEST(HandleFaults_Owner, KeepOnAnyFailureKeepsEveryFailure)
    {
        for(const hipError_t error : {kRefused, kFailed})
        {
            SCOPED_TRACE(hipGetErrorName(error));
            const auto p = this->create();
            ASSERT_NE(p, nullptr);
            typename TestFixture::Owner owner(p);
            faults::failCall(TypeParam::call, 1, error);
            EXPECT_EQ(owner.release(KeepOn::AnyFailure), error);
            EXPECT_EQ(owner.get(), p);
            EXPECT_EQ(owner.release(KeepOn::AnyFailure), hipSuccess);
            EXPECT_FALSE(owner);
            EXPECT_FALSE(TypeParam::alive(p));
            EXPECT_EQ(this->frees(), 2);
        }
    }

    TYPED_TEST(HandleFaults_Owner, MoveTransfersOwnership)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        {
            typename TestFixture::Owner from(p);
            typename TestFixture::Owner to(std::move(from));
            EXPECT_FALSE(from);
            EXPECT_EQ(from.get(), nullptr);
            EXPECT_EQ(to.get(), p);
            EXPECT_EQ(from.release(), hipSuccess);
            EXPECT_EQ(this->frees(), 0) << "the moved-from owner freed the resource";
        }
        EXPECT_EQ(this->frees(), 1) << "only the owner it moved to should free it, once";
        EXPECT_FALSE(TypeParam::alive(p));
        EXPECT_TRUE(Recorder::logged.empty());
    }

    // Assigning over an owner frees what it held, as its destructor would.
    TYPED_TEST(HandleFaults_Owner, MoveAssignmentFreesTheOldResource)
    {
        const auto old = this->create();
        const auto p   = this->create();
        ASSERT_NE(old, nullptr);
        ASSERT_NE(p, nullptr);
        {
            typename TestFixture::Owner to(old);
            typename TestFixture::Owner from(p);
            to = std::move(from);
            EXPECT_EQ(to.get(), p);
            EXPECT_FALSE(from);
            EXPECT_EQ(this->frees(), 1);
            EXPECT_FALSE(TypeParam::alive(old));
            EXPECT_TRUE(TypeParam::alive(p));
        }
        EXPECT_EQ(this->frees(), 2);
        EXPECT_FALSE(TypeParam::alive(p));
        EXPECT_TRUE(Recorder::logged.empty());
    }

    TYPED_TEST(HandleFaults_Owner, MoveAssignmentReportsARefusedOldResource)
    {
        const auto old = this->create();
        const auto p   = this->create();
        ASSERT_NE(old, nullptr);
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner to(old);
        typename TestFixture::Owner from(p);
        faults::failCall(TypeParam::call, 1, kRefused);
        to = std::move(from);
        EXPECT_EQ(to.get(), p);
        EXPECT_TRUE(TypeParam::alive(old));
        EXPECT_EQ(Recorder::kept.size(), TypeParam::retried ? 1u : 0u);
        ASSERT_EQ(Recorder::logged.size(), 1u);
        EXPECT_EQ(Recorder::logged[0].error, kRefused);
        EXPECT_EQ(Recorder::logged[0].kept, TypeParam::retried);
    }

    TYPED_TEST(HandleFaults_Owner, SelfMoveAssignmentKeepsTheResource)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner  owner(p);
        typename TestFixture::Owner& alias = owner;
        owner                              = std::move(alias);
        EXPECT_EQ(owner.get(), p);
        EXPECT_EQ(this->frees(), 0);
    }

    TYPED_TEST(HandleFaults_Owner, AbandonGivesUpWithoutFreeing)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        {
            typename TestFixture::Owner owner(p);
            EXPECT_EQ(owner.abandon(), p);
            EXPECT_FALSE(owner);
        }
        EXPECT_EQ(this->frees(), 0);
        EXPECT_TRUE(TypeParam::alive(p));
        EXPECT_TRUE(Recorder::logged.empty());
    }

    TYPED_TEST(HandleFaults_Owner, DestructorFreesWithoutReporting)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        {
            typename TestFixture::Owner owner(p);
        }
        EXPECT_EQ(this->frees(), 1);
        EXPECT_FALSE(TypeParam::alive(p));
        EXPECT_TRUE(Recorder::kept.empty());
        EXPECT_TRUE(Recorder::logged.empty());
    }

    // A destructor whose free HIP refuses gives a buffer to the retry table. An
    // event or module, which the table can't hold, leaks. Either way it's logged.
    TYPED_TEST(HandleFaults_Owner, DestructorKeepsRefusedBufferForRetry)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        faults::failCall(TypeParam::call, 1, kRefused);
        {
            typename TestFixture::Owner owner(p);
        }
        EXPECT_EQ(this->frees(), 1);
        EXPECT_TRUE(TypeParam::alive(p));
        if(TypeParam::retried)
        {
            ASSERT_EQ(Recorder::kept.size(), 1u);
            EXPECT_EQ(Recorder::kept[0].buffer, p);
            EXPECT_EQ(Recorder::kept[0].host, TypeParam::host);
        }
        else
            EXPECT_TRUE(Recorder::kept.empty());
        ASSERT_EQ(Recorder::logged.size(), 1u);
        EXPECT_EQ(Recorder::logged[0].call, TypeParam::call);
        EXPECT_EQ(Recorder::logged[0].error, kRefused);
        EXPECT_EQ(Recorder::logged[0].kept, TypeParam::retried);
    }

    TYPED_TEST(HandleFaults_Owner, DestructorLogsLeakWhenRetryTableIsFull)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        Recorder::keepSucceeds = false;
        faults::failCall(TypeParam::call, 1, kRefused);
        {
            typename TestFixture::Owner owner(p);
        }
        EXPECT_EQ(Recorder::kept.size(), TypeParam::retried ? 1u : 0u);
        ASSERT_EQ(Recorder::logged.size(), 1u);
        EXPECT_FALSE(Recorder::logged[0].kept);
        EXPECT_TRUE(TypeParam::alive(p));
    }

    // Only a refusal goes to the retry table. The destructor doesn't free the
    // resource a second time.
    TYPED_TEST(HandleFaults_Owner, DestructorLogsOtherError)
    {
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        faults::failCall(TypeParam::call, 1, kFailed);
        {
            typename TestFixture::Owner owner(p);
        }
        EXPECT_EQ(this->frees(), 1);
        EXPECT_TRUE(Recorder::kept.empty());
        ASSERT_EQ(Recorder::logged.size(), 1u);
        EXPECT_EQ(Recorder::logged[0].call, TypeParam::call);
        EXPECT_EQ(Recorder::logged[0].error, kFailed);
        EXPECT_FALSE(Recorder::logged[0].kept);
    }

    // An exception out of the noexcept destructor would end the process, so this
    // case passes only if the destructor catches what the log throws.
    TYPED_TEST(HandleFaults_Owner, DestructorSurvivesThrowingLog)
    {
        for(const hipError_t error : {kRefused, kFailed})
        {
            SCOPED_TRACE(hipGetErrorName(error));
            Recorder::reset();
            Recorder::logThrows = true;
            const auto p        = this->create();
            ASSERT_NE(p, nullptr);
            faults::failCall(TypeParam::call, 1, error);
            {
                typename TestFixture::Owner owner(p);
            }
            EXPECT_EQ(Recorder::logged.size(), 1u) << "the destructor should try to log";
            EXPECT_EQ(Recorder::kept.size(), error == kRefused && TypeParam::retried ? 1u : 0u);
        }
    }

    // HIP itself refuses the free during a real global-mode capture, with the
    // error release() keeps the resource for.
    TYPED_TEST(HandleFaults_Owner, RealCaptureRefusalKeepsOwnership)
    {
        if(!TypeParam::realResource)
            GTEST_SKIP() << "stand-in modules aren't HIP modules";
        const auto p = this->create();
        ASSERT_NE(p, nullptr);
        typename TestFixture::Owner owner(p);
        hipStream_t                 stream = nullptr;
        ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
        ASSERT_EQ(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), hipSuccess);
        const hipError_t during = owner.release();
        hipGraph_t       graph  = nullptr;
        static_cast<void>(hipStreamEndCapture(stream, &graph));
        if(graph != nullptr)
            static_cast<void>(hipGraphDestroy(graph));
        static_cast<void>(hipGetLastError());
        static_cast<void>(hipStreamDestroy(stream));
        if(during == hipSuccess)
            GTEST_SKIP() << "this HIP runtime allows " << TypeParam::call
                         << " during global capture";

        EXPECT_EQ(during, kRefused);
        EXPECT_EQ(owner.get(), p);
        EXPECT_EQ(owner.release(), hipSuccess);
        EXPECT_FALSE(TypeParam::alive(p));
    }

    // The device address of a pinned host buffer.
    class HandleFaults_PinnedHostBuffer : public OwnerCase
    {
    protected:
        using Buffer = PinnedHostBufferKind::Owner;

        // A new buffer, mapped, with the call counts restarted. Empty after
        // recording a failure.
        static Buffer mapped()
        {
            Buffer buffer(PinnedHostBufferKind::create());
            EXPECT_TRUE(buffer) << "hipHostMalloc failed";
            if(buffer)
                EXPECT_EQ(buffer.map(), hipSuccess);
            faults::failCall(nullptr, 0, hipSuccess);
            return buffer;
        }
    };

    TEST_F(HandleFaults_PinnedHostBuffer, MapGivesTheDeviceAddress)
    {
        Buffer buffer(PinnedHostBufferKind::create());
        ASSERT_TRUE(buffer);
        EXPECT_EQ(buffer.device(), nullptr);
        EXPECT_EQ(buffer.map(), hipSuccess);
        void* expected = nullptr;
        ASSERT_EQ(hipHostGetDevicePointer(&expected, buffer.get(), 0), hipSuccess);
        EXPECT_NE(buffer.device(), nullptr);
        EXPECT_EQ(buffer.device(), expected);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, FailedMapLeavesBufferUnmapped)
    {
        Buffer buffer(PinnedHostBufferKind::create());
        ASSERT_TRUE(buffer);
        void* const host = buffer.get();
        faults::failCall("hipHostGetDevicePointer", 1, kFailed);
        EXPECT_EQ(buffer.map(), kFailed);
        EXPECT_EQ(buffer.device(), nullptr);
        EXPECT_EQ(buffer.get(), host);
        EXPECT_EQ(buffer.release(), hipSuccess);
        EXPECT_FALSE(faults::isLive(host));
    }

    TEST_F(HandleFaults_PinnedHostBuffer, FailedRemapKeepsDeviceAddress)
    {
        Buffer buffer = mapped();
        ASSERT_NE(buffer.device(), nullptr);
        void* const device = buffer.device();
        faults::failCall("hipHostGetDevicePointer", 1, kFailed);
        EXPECT_EQ(buffer.map(), kFailed);
        EXPECT_EQ(buffer.device(), device);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, EmptyBufferDoesNotMap)
    {
        Buffer empty;
        faults::failCall(nullptr, 0, hipSuccess);
        EXPECT_EQ(empty.map(), hipErrorInvalidValue);
        EXPECT_EQ(empty.device(), nullptr);
        EXPECT_EQ(faults::callCount("hipHostGetDevicePointer"), 0);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, RefusalKeepsDeviceAddress)
    {
        Buffer buffer = mapped();
        ASSERT_NE(buffer.device(), nullptr);
        void* const device = buffer.device();
        faults::failCall("hipHostFree", 1, kRefused);
        EXPECT_EQ(buffer.release(), kRefused);
        EXPECT_EQ(buffer.device(), device);
        faults::failCall("hipHostFree", 1, kFailed);
        EXPECT_EQ(buffer.release(KeepOn::AnyFailure), kFailed);
        EXPECT_EQ(buffer.device(), device);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, ReleaseClearsDeviceAddress)
    {
        for(const hipError_t error : {hipSuccess, kFailed})
        {
            SCOPED_TRACE(hipGetErrorName(error));
            Buffer buffer = mapped();
            ASSERT_NE(buffer.device(), nullptr);
            faults::failCall(error == hipSuccess ? nullptr : "hipHostFree", 1, error);
            EXPECT_EQ(buffer.release(), error);
            EXPECT_FALSE(buffer);
            EXPECT_EQ(buffer.device(), nullptr);
        }
    }

    TEST_F(HandleFaults_PinnedHostBuffer, DeviceAddressMovesWithBuffer)
    {
        Buffer from = mapped();
        ASSERT_NE(from.device(), nullptr);
        void* const host   = from.get();
        void* const device = from.device();
        Buffer      to(std::move(from));
        EXPECT_EQ(from.get(), nullptr);
        EXPECT_EQ(from.device(), nullptr);
        EXPECT_EQ(to.get(), host);
        EXPECT_EQ(to.device(), device);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, MoveAssignmentMovesDeviceAddress)
    {
        Buffer to   = mapped();
        Buffer from = mapped();
        ASSERT_NE(to.device(), nullptr);
        ASSERT_NE(from.device(), nullptr);
        void* const host   = from.get();
        void* const device = from.device();
        to                 = std::move(from);
        EXPECT_EQ(to.get(), host);
        EXPECT_EQ(to.device(), device);
        EXPECT_EQ(from.device(), nullptr);
        EXPECT_EQ(faults::callCount("hipHostFree"), 1) << "the buffer `to` held should be freed";
    }

    TEST_F(HandleFaults_PinnedHostBuffer, SelfMoveAssignmentKeepsDeviceAddress)
    {
        Buffer buffer = mapped();
        ASSERT_NE(buffer.device(), nullptr);
        void* const host   = buffer.get();
        void* const device = buffer.device();
        Buffer&     alias  = buffer;
        buffer             = std::move(alias);
        EXPECT_EQ(buffer.get(), host);
        EXPECT_EQ(buffer.device(), device);
        EXPECT_EQ(faults::callCount("hipHostFree"), 0);
    }

    TEST_F(HandleFaults_PinnedHostBuffer, AbandonClearsDeviceAddress)
    {
        Buffer buffer = mapped();
        ASSERT_NE(buffer.device(), nullptr);
        void* const host = buffer.get();
        EXPECT_EQ(buffer.abandon(), host);
        EXPECT_EQ(buffer.device(), nullptr);
        EXPECT_EQ(faults::callCount("hipHostFree"), 0);
        EXPECT_TRUE(faults::isLive(host));
    }
} // namespace
