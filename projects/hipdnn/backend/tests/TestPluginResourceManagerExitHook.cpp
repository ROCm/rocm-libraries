// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <atomic>
#include <cstddef>
#include <memory>

#include <gtest/gtest.h>

#include "HeapUsage.hpp"
#include "plugin/PluginResourceManagerBase.hpp"

using namespace hipdnn_backend::plugin::detail;

// The exit handler and the retiring deleter each give up a registration exactly once. Whichever
// of the two gives it up second frees it, so exactly one of the two marks returns true.

TEST(TestPluginResourceManagerExitHook, FiredThenOrphanedFreesOnce)
{
    ExitHookRegistration registration;

    EXPECT_FALSE(markFired(registration));
    EXPECT_TRUE(markOrphaned(registration));
}

TEST(TestPluginResourceManagerExitHook, OrphanedThenFiredFreesOnce)
{
    ExitHookRegistration registration;

    EXPECT_FALSE(markOrphaned(registration));
    EXPECT_TRUE(markFired(registration));
}

TEST(TestPluginResourceManagerExitHook, SecondMarkFiredNeverFrees)
{
    ExitHookRegistration registration;

    EXPECT_FALSE(markOrphaned(registration));
    // Completes the handoff; its result is covered by OrphanedThenFiredFreesOnce.
    static_cast<void>(markFired(registration));

    EXPECT_FALSE(markFired(registration));
}

TEST(TestPluginResourceManagerExitHook, SecondMarkOrphanedNeverFrees)
{
    ExitHookRegistration registration;

    EXPECT_FALSE(markFired(registration));
    // Completes the handoff; its result is covered by FiredThenOrphanedFreesOnce.
    static_cast<void>(markOrphaned(registration));

    EXPECT_FALSE(markOrphaned(registration));
}

#if defined(__GLIBC__)

using hipdnn_backend::test_utilities::heapBytesInUse;
using hipdnn_backend::test_utilities::K_SANITIZED_ALLOCATOR;

namespace
{

// A registration as the exit path sees it: registered and armed. It is never passed to
// __cxa_atexit, so nothing but the test itself runs its handler. Whether exit has begun is the
// state of shutdownFlag.
ExitHookRegistration* makeRegisteredRegistration(std::atomic<bool>& shutdownFlag)
{
    auto registration = std::make_unique<ExitHookRegistration>();
    registration->shutdownFlag = &shutdownFlag;
    registration->armed.store(true, std::memory_order_release);
    registration->registered = true;
    return registration.release();
}

// Runs runCycle for a few warm-up cycles, which fill lazily created allocator state, then measures
// the heap growth over many more. runCycle returns false when a cycle did not behave as expected.
template <typename Cycle>
void expectNoHeapGrowth(const char* scenario, Cycle runCycle)
{
    constexpr int WARMUP_CYCLES = 50;
    constexpr int CYCLES = 1000;
    // A leaked registration costs at least 32 bytes of glibc heap, so leaking one per cycle grows
    // the heap by at least 1000 * 32 = 32000 bytes, nearly eight times this bound.
    constexpr size_t MAX_GROWTH_BYTES = size_t{4} * 1024;

    int failedCycles = 0;
    for(int i = 0; i < WARMUP_CYCLES; ++i)
    {
        failedCycles += runCycle() ? 0 : 1;
    }

    const size_t before = heapBytesInUse();
    for(int i = 0; i < CYCLES; ++i)
    {
        failedCycles += runCycle() ? 0 : 1;
    }
    const size_t after = heapBytesInUse();

    EXPECT_EQ(failedCycles, 0) << scenario;
    const size_t growth = after > before ? after - before : 0;
    EXPECT_LT(growth, MAX_GROWTH_BYTES)
        << scenario << ": heap in use grew by " << growth << " bytes over " << CYCLES << " cycles";
}

} // namespace

// These end-to-end cases can observe only that the calls complete and leave the flag set. Whether
// each registration is freed is measured by RetiredRegistrationsDoNotGrowHeap; that it is freed
// no more than once is visible only under AddressSanitizer.

TEST(TestPluginResourceManagerExitHook, HandlerFiresThenRetireAtExitReleasesRegistration)
{
    std::atomic<bool> shutdownFlag{false};
    auto* const registration = makeRegisteredRegistration(shutdownFlag);

    // The armed handler marks exit, so the retire that follows finds it begun.
    setShutdownFlagIfArmed(registration);
    retireExitHook(registration);

    EXPECT_TRUE(shutdownFlag.load(std::memory_order_acquire));
}

TEST(TestPluginResourceManagerExitHook, RetireAtExitThenHandlerFiresReleasesRegistration)
{
    std::atomic<bool> shutdownFlag{true};
    auto* const registration = makeRegisteredRegistration(shutdownFlag);

    retireExitHook(registration);
    setShutdownFlagIfArmed(registration);

    EXPECT_TRUE(shutdownFlag.load(std::memory_order_acquire));
}

TEST(TestPluginResourceManagerExitHook, NormalRetireOfUnregisteredHookReleasesOnce)
{
    std::atomic<bool> shutdownFlag{false};
    auto registration = std::make_unique<ExitHookRegistration>();
    registration->shutdownFlag = &shutdownFlag;

    retireExitHook(registration.release());

    EXPECT_FALSE(shutdownFlag.load(std::memory_order_acquire));
}

TEST(TestPluginResourceManagerExitHook, NormalRetireOfRegisteredHookRunsHandlerAsNoOp)
{
    std::atomic<bool> shutdownFlag{false};
    auto registration = std::make_unique<ExitHookRegistration>();
    registration->shutdownFlag = &shutdownFlag;

    registerExitHook(*registration);
    EXPECT_TRUE(registration->registered);

    // __cxa_finalize runs the disarmed handler and removes its exit-list entry before the
    // registration is freed, so no exit-time handler is left pointing at it or at the local flag.
    retireExitHook(registration.release());

    EXPECT_FALSE(shutdownFlag.load(std::memory_order_acquire));
}

TEST(TestPluginResourceManagerExitHook, RetiredRegistrationsDoNotGrowHeap)
{
    if constexpr(K_SANITIZED_ALLOCATOR)
    {
        GTEST_SKIP() << "A sanitizer replaces the allocator, so mallinfo does not measure it";
    }

    std::atomic<bool> handlerFirstFlag{false};
    expectNoHeapGrowth("handler fires, then retire at exit", [&handlerFirstFlag] {
        handlerFirstFlag.store(false, std::memory_order_release);
        auto* const registration = makeRegisteredRegistration(handlerFirstFlag);
        setShutdownFlagIfArmed(registration);
        retireExitHook(registration);
        return handlerFirstFlag.load(std::memory_order_acquire);
    });

    std::atomic<bool> retireFirstFlag{true};
    expectNoHeapGrowth("retire at exit, then handler fires", [&retireFirstFlag] {
        auto* const registration = makeRegisteredRegistration(retireFirstFlag);
        retireExitHook(registration);
        setShutdownFlagIfArmed(registration);
        return retireFirstFlag.load(std::memory_order_acquire);
    });

    // __cxa_finalize runs the disarmed handler and frees its exit-list entry, so neither the
    // registrations nor the exit list grow.
    std::atomic<bool> normalRetireFlag{false};
    expectNoHeapGrowth("normal retire of a registered hook", [&normalRetireFlag] {
        auto registration = std::make_unique<ExitHookRegistration>();
        registration->shutdownFlag = &normalRetireFlag;
        registerExitHook(*registration);
        const bool registered = registration->registered;
        retireExitHook(registration.release());
        return registered && !normalRetireFlag.load(std::memory_order_acquire);
    });
}

#endif
