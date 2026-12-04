// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <atomic>
#include <memory>

#include <gtest/gtest.h>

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

namespace
{

// A registration as the exit path sees it: registered, armed, and with exit already begun. It is
// never passed to __cxa_atexit, so nothing but the test itself runs its handler.
ExitHookRegistration* makeRegistrationAtExit(std::atomic<bool>& shutdownFlag)
{
    auto registration = std::make_unique<ExitHookRegistration>();
    registration->shutdownFlag = &shutdownFlag;
    registration->armed.store(true, std::memory_order_release);
    registration->registered = true;
    return registration.release();
}

} // namespace

// These end-to-end cases can observe only that the calls complete and leave the flag set. Whether
// the registration is freed exactly once (no leak, no double free) is visible only under
// AddressSanitizer with leak detection.

TEST(TestPluginResourceManagerExitHook, HandlerFiresThenRetireAtExitReleasesRegistration)
{
    std::atomic<bool> shutdownFlag{true};
    auto* const registration = makeRegistrationAtExit(shutdownFlag);

    setShutdownFlagIfArmed(registration);
    retireExitHook(registration);

    EXPECT_TRUE(shutdownFlag.load(std::memory_order_acquire));
}

TEST(TestPluginResourceManagerExitHook, RetireAtExitThenHandlerFiresReleasesRegistration)
{
    std::atomic<bool> shutdownFlag{true};
    auto* const registration = makeRegistrationAtExit(shutdownFlag);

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

#endif
