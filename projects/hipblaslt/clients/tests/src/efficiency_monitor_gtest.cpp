// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// ROCM-30983 (WSL2/DXG hipblaslt-bench crash): GetAMDSMIIndex() itself needs
// a real AMD-SMI/HIP session, which this client test binary can't fake. So
// the NOT_SUPPORTED-tolerance and fallback-index policy that fixes the crash
// is factored into decideBdfMatch() / selectFallbackAmdsmiIndex()
// (efficiency_monitor.hpp) - pure functions with no HIP/AMD-SMI device calls -
// and exercised directly here. A regression that deletes the
// isAmdsmiTelemetryUnavailable() branch from decideBdfMatch() and restores an
// unconditional throw would turn smoke_NotSupportedFallsBackInsteadOfThrowing's
// ReturnIndex into a Throw and fail the test.

#include "efficiency_monitor.hpp"

#include <gtest/gtest.h>

#ifndef _WIN32
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <vector>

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

    // ROCM-34389: on APUs (for example gfx1150) amdsmi_get_gpu_xcd_counter()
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
        SysclkSource source = selectSysclkSource(AMDSMI_STATUS_NOT_SUPPORTED, /*xcdCount=*/8);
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

    // Inject clock readings in the death-test child so telemetry support and
    // instantaneous GPU clocks cannot change the expected results.
    enum class ClockResponse
    {
        Hardware,
        Available,
        PowerGated,
    };
    std::atomic<ClockResponse> g_clockResponse{ClockResponse::Hardware};

    template <typename Fn>
    Fn realAmdsmi(const char* name)
    {
        return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
    }
} // namespace

#if AMDSMI_LIB_VERSION_MAJOR >= 25
extern "C" amdsmi_status_t amdsmi_get_gpu_xcd_counter(amdsmi_processor_handle processor_handle,
                                                      uint16_t*               xcd_count)
{
    if(g_clockResponse != ClockResponse::Hardware)
    {
        *xcd_count = 0;
        return AMDSMI_STATUS_SUCCESS;
    }
    static auto real
        = realAmdsmi<decltype(&amdsmi_get_gpu_xcd_counter)>("amdsmi_get_gpu_xcd_counter");
    return real(processor_handle, xcd_count);
}
#endif

extern "C" amdsmi_status_t amdsmi_get_clk_freq(amdsmi_processor_handle processor_handle,
                                               amdsmi_clk_type_t       clk_type,
                                               amdsmi_frequencies_t*   f)
{
    const auto response = g_clockResponse.load();
    if(response == ClockResponse::Hardware)
    {
        static auto real = realAmdsmi<decltype(&amdsmi_get_clk_freq)>("amdsmi_get_clk_freq");
        return real(processor_handle, clk_type, f);
    }

    if(clk_type != AMDSMI_CLK_TYPE_SYS && clk_type != AMDSMI_CLK_TYPE_MEM)
        return AMDSMI_STATUS_NOT_SUPPORTED;

    *f               = {};
    f->num_supported = 2;
    f->current       = response == ClockResponse::PowerGated ? UINT32_MAX : 1;
    f->frequency[0]  = 100000000;
    f->frequency[1]  = clk_type == AMDSMI_CLK_TYPE_SYS ? 1500000000 : 600000000;
    return AMDSMI_STATUS_SUCCESS;
}

namespace
{
    [[noreturn]] void runMonitorChild(ClockResponse response, double sysMhz, double memMhz)
    {
        if(setenv("HIPBLASLT_BENCH_FREQ", "1", 1) != 0)
            std::_Exit(EXIT_FAILURE);
        g_clockResponse = response;
        auto monitor    = EfficiencyMonitor::create();
        if(!monitor->enabled())
            std::_Exit(EXIT_FAILURE);
        monitor->setDeviceId(0);
        monitor->start();
        // stop() waits for the worker, which always takes at least one sample.
        monitor->stop();

        const std::vector<double> expectedSysclk{sysMhz};
        EXPECT_EQ(monitor->getAllAverageSYSCLK(), expectedSysclk);
        EXPECT_EQ(monitor->getAllMedianSYSCLK(), expectedSysclk);
        EXPECT_DOUBLE_EQ(monitor->getLowestAverageSYSCLK(), sysMhz);
        EXPECT_DOUBLE_EQ(monitor->getLowestMedianSYSCLK(), sysMhz);
        EXPECT_DOUBLE_EQ(monitor->getAverageMEMCLK(), memMhz);
        EXPECT_DOUBLE_EQ(monitor->getMedianMEMCLK(), memMhz);

        // The parent captures stderr from the death-test child.
        const auto& result = *::testing::UnitTest::GetInstance()->current_test_info()->result();
        for(int i = 0; i < result.total_part_count(); ++i)
            std::fprintf(stderr, "%s\n", result.GetTestPartResult(i).message());
        std::_Exit(result.Passed() ? EXIT_SUCCESS : EXIT_FAILURE);
    }

    bool amdsmiSeesAGpu()
    {
        if(amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS)
            return false;
        uint32_t sockets = 0;
        bool     found
            = amdsmi_get_socket_handles(&sockets, nullptr) == AMDSMI_STATUS_SUCCESS && sockets > 0;
        amdsmi_shut_down();
        return found;
    }

    void expectMonitorClocks(ClockResponse response, double sysMhz, double memMhz)
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            GTEST_SKIP() << "No GPU available";
        if(!amdsmiSeesAGpu())
            GTEST_SKIP() << "AMD-SMI cannot see a GPU on this machine";
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            runMonitorChild(response, sysMhz, memMhz), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
    }

    TEST(EfficiencyMonitorSmoke, smoke_MonitorReportsClocksWithoutXcds)
    {
        expectMonitorClocks(ClockResponse::Available, 1500.0, 600.0);
    }

    TEST(EfficiencyMonitorSmoke, smoke_MonitorSkipsPowerGatedClocks)
    {
        expectMonitorClocks(ClockResponse::PowerGated, 0.0, 0.0);
    }
} // namespace
#endif // !_WIN32
