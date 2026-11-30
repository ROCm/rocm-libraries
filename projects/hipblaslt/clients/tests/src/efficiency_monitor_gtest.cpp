// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only regression tests for ROCM-30983 (WSL2/DXG hipblaslt-bench crash)
// and ROCM-34389 (APU hipblaslt-bench crash with HIPBLASLT_BENCH_FREQ).
//
// GetAMDSMIIndex() itself needs a real AMD-SMI/HIP session, which this
// client test binary can't fake. So the NOT_SUPPORTED-tolerance and
// fallback-index policy that fixes the crash is factored into
// decideBdfMatch() / selectFallbackAmdsmiIndex() (efficiency_monitor.hpp) -
// pure functions with no HIP/AMD-SMI device calls - and exercised directly
// here. A regression that deletes the isAmdsmiTelemetryUnavailable() branch
// from decideBdfMatch() and restores an unconditional throw would turn
// smoke_NotSupportedFallsBackInsteadOfThrowing's ReturnIndex into a Throw and
// fail the test.
//
// Smoke tier: PR CI runs hipBLASLt with TEST_TYPE=quick, which selects
// --gtest_filter=*smoke* (test/therock/test_hipblaslt.py). The test names
// below carry the `smoke` token so this fast, host-only guard runs on the PR
// gate, not only in the full/nightly lane.
//
// The ROCM-34389 Monitor* cases drive the real monitor on GPU 0. This file
// overrides two AMD-SMI calls for the whole binary; they forward to AMD-SMI
// unless a death-test child sets g_injectApuAnswers.

#include "efficiency_monitor.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <thread>

#ifndef _WIN32
#include <dlfcn.h>
#endif

// isAmdsmiTelemetryUnavailable()/decideBdfMatch() and the AMD-SMI status enum
// they classify are only declared under !_WIN32 (efficiency_monitor.hpp
// mirrors the platform split already in efficiency_monitor.cpp; AMD-SMI is
// not used on Windows).
#ifndef _WIN32
namespace
{
    constexpr uint64_t kHipPciId   = 0x1234;
    constexpr uint64_t kOtherPciId = 0x5678;

    TEST(EfficiencyMonitorSmoke, smoke_NotSupportedIsTolerated)
    {
        EXPECT_TRUE(isAmdsmiTelemetryUnavailable(AMDSMI_STATUS_NOT_SUPPORTED));
    }

    TEST(EfficiencyMonitorSmoke, smoke_SuccessIsNotTelemetryUnavailable)
    {
        EXPECT_FALSE(isAmdsmiTelemetryUnavailable(AMDSMI_STATUS_SUCCESS));
    }

    TEST(EfficiencyMonitorSmoke, smoke_OtherFailuresStayFatal)
    {
        EXPECT_FALSE(isAmdsmiTelemetryUnavailable(AMDSMI_STATUS_UNKNOWN_ERROR));
    }

    // The actual ROCM-30983 regression check: NOT_SUPPORTED must fall back,
    // not throw.
    TEST(EfficiencyMonitorSmoke, smoke_NotSupportedFallsBackInsteadOfThrowing)
    {
        BdfMatchDecision decision = decideBdfMatch(AMDSMI_STATUS_NOT_SUPPORTED,
                                                    /*smiIndex=*/0,
                                                    /*amdSmiPciId=*/0,
                                                    kHipPciId,
                                                    /*hipDeviceIndex=*/0,
                                                    /*amdsmiDeviceCount=*/1);
        EXPECT_EQ(decision.action, BdfMatchAction::ReturnIndex);
        EXPECT_EQ(decision.index, 0u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_OtherFailuresThrow)
    {
        BdfMatchDecision decision = decideBdfMatch(AMDSMI_STATUS_UNKNOWN_ERROR,
                                                    /*smiIndex=*/0,
                                                    /*amdSmiPciId=*/0,
                                                    kHipPciId,
                                                    /*hipDeviceIndex=*/0,
                                                    /*amdsmiDeviceCount=*/1);
        EXPECT_EQ(decision.action, BdfMatchAction::Throw);
    }

    TEST(EfficiencyMonitorSmoke, smoke_SuccessfulMatchReturnsMatchingIndex)
    {
        BdfMatchDecision decision = decideBdfMatch(AMDSMI_STATUS_SUCCESS,
                                                    /*smiIndex=*/2,
                                                    /*amdSmiPciId=*/kHipPciId,
                                                    kHipPciId,
                                                    /*hipDeviceIndex=*/0,
                                                    /*amdsmiDeviceCount=*/4);
        EXPECT_EQ(decision.action, BdfMatchAction::ReturnIndex);
        EXPECT_EQ(decision.index, 2u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_SuccessfulNonMatchContinuesSearching)
    {
        BdfMatchDecision decision = decideBdfMatch(AMDSMI_STATUS_SUCCESS,
                                                    /*smiIndex=*/0,
                                                    /*amdSmiPciId=*/kOtherPciId,
                                                    kHipPciId,
                                                    /*hipDeviceIndex=*/0,
                                                    /*amdsmiDeviceCount=*/1);
        EXPECT_EQ(decision.action, BdfMatchAction::ContinueSearch);
    }

    // Reviewer concern: a fixed "processor 0" fallback silently attributes
    // telemetry to the wrong GPU whenever the user targets a device other
    // than 0 on a multi-GPU WSL host. The fallback must track
    // hipDeviceIndex instead of ignoring it.
    TEST(EfficiencyMonitorSmoke, smoke_FallbackUsesHipDeviceIndexNotAlwaysZero)
    {
        EXPECT_EQ(selectFallbackAmdsmiIndex(/*hipDeviceIndex=*/2, /*amdsmiDeviceCount=*/4), 2u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_FallbackClampsOutOfRangeDeviceIndex)
    {
        EXPECT_EQ(selectFallbackAmdsmiIndex(/*hipDeviceIndex=*/9, /*amdsmiDeviceCount=*/4), 3u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_FallbackHandlesNegativeDeviceIndex)
    {
        EXPECT_EQ(selectFallbackAmdsmiIndex(/*hipDeviceIndex=*/-1, /*amdsmiDeviceCount=*/4), 0u);
    }

    // ROCM-34389: on APUs (gfx1150, gfx1170) amdsmi_get_gpu_xcd_counter()
    // returns success with 0 XCDs. Sampling 0 clocks left the per-XCD vectors
    // empty, and the HIPBLASLT_BENCH_FREQ report read element 0 of them.
    TEST(EfficiencyMonitorSmoke, smoke_ZeroXcdsFallsBackToSysclk)
    {
        SysclkSource source = selectSysclkSource(AMDSMI_STATUS_SUCCESS, /*xcdCount=*/0);
        EXPECT_FALSE(source.perXcdMetrics);
        EXPECT_EQ(source.xcdCount, 1u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_XcdCounterFailureFallsBackToSysclk)
    {
        SysclkSource source = selectSysclkSource(AMDSMI_STATUS_NOT_SUPPORTED, /*xcdCount=*/0);
        EXPECT_FALSE(source.perXcdMetrics);
        EXPECT_EQ(source.xcdCount, 1u);
    }

    TEST(EfficiencyMonitorSmoke, smoke_ReportedXcdsUsePerXcdMetrics)
    {
        SysclkSource source = selectSysclkSource(AMDSMI_STATUS_SUCCESS, /*xcdCount=*/8);
        EXPECT_TRUE(source.perXcdMetrics);
        EXPECT_EQ(source.xcdCount, 8u);
    }

    amdsmi_frequencies_t makeFrequencies(uint32_t numSupported, uint32_t current)
    {
        amdsmi_frequencies_t freq{};
        freq.num_supported = numSupported;
        freq.current       = current;
        for(uint32_t i = 0; i < AMDSMI_MAX_NUM_FREQUENCIES; i++)
            freq.frequency[i] = (i + 1) * 100000000ull;
        return freq;
    }

    TEST(EfficiencyMonitorSmoke, smoke_CurrentClockReadsCurrentLevel)
    {
        uint64_t hz = 0;
        EXPECT_TRUE(currentClockHz(makeFrequencies(/*numSupported=*/3, /*current=*/2), hz));
        EXPECT_EQ(hz, 300000000ull);
    }

    // ROCM-34389: AMD-SMI returns success with current == (uint32_t)-1 for a
    // power-gated clock domain (amdsmi.h, amdsmi_frequencies_t::current). The
    // monitor's sampling thread used it as an index and crashed on Strix Point.
    TEST(EfficiencyMonitorSmoke, smoke_PowerGatedClockHasNoCurrentLevel)
    {
        uint64_t hz = 0;
        EXPECT_FALSE(currentClockHz(makeFrequencies(/*numSupported=*/3, UINT32_MAX), hz));
        EXPECT_EQ(hz, 0u);
    }

    // A current level past num_supported but still inside frequency[] is
    // also invalid; this case fails cleanly, without reading out of bounds,
    // if the num_supported check is dropped.
    TEST(EfficiencyMonitorSmoke, smoke_CurrentLevelPastNumSupportedIsRejected)
    {
        uint64_t hz = 0;
        EXPECT_FALSE(currentClockHz(makeFrequencies(/*numSupported=*/3, /*current=*/3), hz));
        EXPECT_EQ(hz, 0u);
    }

    // AMD-SMI answers an APU gives, injected into the death-test child only.
    enum ApuAnswer : int
    {
        kZeroXcds        = 1, // amdsmi_get_gpu_xcd_counter(): success, 0
        kPowerGatedClock = 2, // amdsmi_get_clk_freq(): success, current == (uint32_t)-1
    };
    std::atomic<int> g_injectApuAnswers{0};

    template <typename Fn>
    Fn realAmdsmi(const char* name)
    {
        return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    }
} // namespace

extern "C" amdsmi_status_t amdsmi_get_gpu_xcd_counter(amdsmi_processor_handle processor_handle,
                                                      uint16_t*               xcd_count)
{
    static auto real
        = realAmdsmi<decltype(&amdsmi_get_gpu_xcd_counter)>("amdsmi_get_gpu_xcd_counter");
    if(g_injectApuAnswers & kZeroXcds)
    {
        *xcd_count = 0;
        return AMDSMI_STATUS_SUCCESS;
    }
    return real(processor_handle, xcd_count);
}

extern "C" amdsmi_status_t amdsmi_get_clk_freq(amdsmi_processor_handle processor_handle,
                                               amdsmi_clk_type_t       clk_type,
                                               amdsmi_frequencies_t*   f)
{
    static auto     real   = realAmdsmi<decltype(&amdsmi_get_clk_freq)>("amdsmi_get_clk_freq");
    amdsmi_status_t status = real(processor_handle, clk_type, f);
    if(status == AMDSMI_STATUS_SUCCESS && (g_injectApuAnswers & kPowerGatedClock))
        f->current = UINT32_MAX;
    return status;
}

namespace
{
    constexpr int kChildPassed      = 0;
    constexpr int kChildNoAmdsmi    = 2;
    constexpr int kChildNotEnabled  = 3;
    constexpr int kChildNoSysclkXcd = 4;

    // Samples clocks around a short sleep on GPU 0 and reads every report
    // value, as hipblaslt-bench does with HIPBLASLT_BENCH_FREQ and
    // HIPBLASLT_BENCH_FREQ_ALL. Before the ROCM-34389 fix, kZeroXcds crashed
    // in getLowestAverageSYSCLK() and kPowerGatedClock crashed in collect().
    [[noreturn]] void runMonitorChild(int answers)
    {
        setenv("HIPBLASLT_BENCH_FREQ", "1", 1);
        g_injectApuAnswers = answers;
        auto monitor       = EfficiencyMonitor::create();
        if(!monitor->enabled())
            std::_Exit(kChildNotEnabled);
        try
        {
            monitor->setDeviceId(0);
        }
        catch(const std::exception&)
        {
            std::_Exit(kChildNoAmdsmi);
        }
        monitor->start();
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        monitor->stop();
        if(monitor->getAllAverageSYSCLK().empty() || monitor->getAllMedianSYSCLK().empty())
            std::_Exit(kChildNoSysclkXcd);
        volatile double sink = monitor->getLowestAverageSYSCLK() + monitor->getLowestMedianSYSCLK()
                               + monitor->getAverageMEMCLK() + monitor->getMedianMEMCLK();
        (void)sink;
        std::_Exit(kChildPassed);
    }

    void expectMonitorSurvives(int answers)
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            GTEST_SKIP() << "No GPU available";
        GTEST_FLAG_SET(death_test_style, "threadsafe");

        bool noAmdsmi   = false;
        auto passOrSkip = [&noAmdsmi](int status) {
            noAmdsmi = ::testing::ExitedWithCode(kChildNoAmdsmi)(status);
            return noAmdsmi || ::testing::ExitedWithCode(kChildPassed)(status);
        };
        EXPECT_EXIT(runMonitorChild(answers), passOrSkip, "");
        if(noAmdsmi)
            GTEST_SKIP() << "AMD-SMI or HIP could not open GPU 0 for clock monitoring";
    }

    TEST(EfficiencyMonitorSmoke, smoke_MonitorSurvivesZeroXcds)
    {
        expectMonitorSurvives(kZeroXcds);
    }

    TEST(EfficiencyMonitorSmoke, smoke_MonitorSurvivesPowerGatedClocks)
    {
        expectMonitorSurvives(kPowerGatedClock);
    }
} // namespace
#endif // !_WIN32
