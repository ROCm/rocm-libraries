// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestTimedFloor.cpp
 * @brief `--min-timed-ms`: immediate collection keeps timing past the stability loop until
 * its timings add up to the floor, within a sample cap; a zero floor changes nothing.
 */

#include <gtest/gtest.h>

#include <hipdnn_bench/TimedFloor.hpp>

#include <cstddef>
#include <vector>

namespace hipdnn_bench
{
namespace
{

using hipdnn_frontend::Error;
using hipdnn_frontend::ExecutionTiming;
using hipdnn_frontend::TimingQuality;
using hipdnn_frontend::autotune::TimedRunOutcome;
using hipdnn_frontend::autotune::detail::runUntilStable;

/// Times every call at @p elapsedMs, device-only as a stalled pass expects, and counts calls.
struct SteadyTimer
{
    float elapsedMs;
    int* calls;

    Error operator()(ExecutionTiming& timing) const
    {
        ++*calls;
        timing.elapsedMs = elapsedMs;
        timing.quality = TimingQuality::DEVICE_ONLY;
        return {};
    }
};

/// Reads negative on every third call, the steady rate the Windows HIP runtime shows
/// (ROCm/rocm-systems#12925), and @p elapsedMs otherwise, in the quality @p stalled expects.
struct EveryThirdNegativeTimer
{
    float elapsedMs;
    bool stalled;
    int* calls;

    Error operator()(ExecutionTiming& timing) const
    {
        ++*calls;
        timing.elapsedMs = *calls % 3 == 0 ? -0.5F : elapsedMs;
        timing.quality = stalled ? TimingQuality::DEVICE_ONLY : TimingQuality::UNSTALLED;
        return {};
    }
};

/// What the stability loop measures a steady kernel as: it converges on its third sample.
TimedRunOutcome stableLoop(float elapsedMs)
{
    int calls = 0;
    auto outcome = runUntilStable(100,
                                  3,
                                  0.05F,
                                  /*stalled=*/true,
                                  SteadyTimer{elapsedMs, &calls},
                                  [](int, float, float, bool) {});
    EXPECT_TRUE(outcome.converged);
    EXPECT_EQ(outcome.timings.size(), 3U);
    return outcome;
}

TEST(TestTimedFloor, AZeroFloorLeavesTheMeasurementAndItsJsonAsBefore)
{
    auto outcome = stableLoop(0.01F);
    const auto before = outcome.timings;
    int calls = 0;
    extendToTimedFloor(outcome, TimedFloor{}, /*stalled=*/true, SteadyTimer{0.01F, &calls});
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(outcome.timings, before);

    nlohmann::json written = {{"iterations", 3}};
    writeTimedFloorSettings(written, TimedFloor{});
    writeTimingStatistics(written, outcome.timings, TimedFloor{});
    // The four statistics the tool wrote before the floor existed, and nothing else.
    const nlohmann::json expected
        = {{"iterations", 3},
           {"robustMeanMs", hipdnn_data_sdk::utilities::detail::robustMean(before)},
           {"min_time_ms", 0.01F},
           {"avg_time_ms", hipdnn_data_sdk::utilities::detail::mean(before)},
           {"stddev_ms", hipdnn_data_sdk::utilities::detail::stddev(before)}};
    EXPECT_EQ(written.dump(), expected.dump());
}

TEST(TestTimedFloor, AShortKernelIsTimedUntilItsTimingsReachTheFloor)
{
    auto outcome = stableLoop(0.25F);
    int calls = 0;
    const TimedFloor floor{2.0, 10000};
    extendToTimedFloor(outcome, floor, /*stalled=*/true, SteadyTimer{0.25F, &calls});
    // 3 loop samples (0.75 ms) and 5 more reach 2 ms, and no further sample is taken.
    EXPECT_EQ(calls, 5);
    ASSERT_EQ(outcome.timings.size(), 8U);
    EXPECT_TRUE(outcome.converged);
    EXPECT_FALSE(outcome.benchmarkFailed);
    EXPECT_FALSE(outcome.restartUnstalled);
    EXPECT_DOUBLE_EQ(timedTotalMs(outcome.timings), 2.0);

    nlohmann::json written;
    writeTimedFloorSettings(written, floor);
    writeTimingStatistics(written, outcome.timings, floor);
    EXPECT_DOUBLE_EQ(written.at("min_timed_ms").get<double>(), 2.0);
    EXPECT_EQ(written.at("max_timed_iterations").get<int>(), 10000);
    EXPECT_DOUBLE_EQ(written.at("timed_total_ms").get<double>(), 2.0);
    EXPECT_FLOAT_EQ(written.at("avg_time_ms").get<float>(), 0.25F);
}

TEST(TestTimedFloor, AKernelAlreadyPastTheFloorTakesNoMoreSamples)
{
    auto outcome = stableLoop(5.0F);
    int calls = 0;
    extendToTimedFloor(
        outcome, TimedFloor{10.0, 10000}, /*stalled=*/true, SteadyTimer{5.0F, &calls});
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(outcome.timings.size(), 3U);
}

TEST(TestTimedFloor, TheSampleCapEndsAFloorTheTimingsNeverReach)
{
    auto outcome = stableLoop(0.001F);
    int calls = 0;
    extendToTimedFloor(
        outcome, TimedFloor{1000.0, 50}, /*stalled=*/true, SteadyTimer{0.001F, &calls});
    EXPECT_EQ(outcome.timings.size(), 50U);
    EXPECT_EQ(calls, 47);
    EXPECT_FALSE(outcome.benchmarkFailed);
}

TEST(TestTimedFloor, AStallThatFailsDuringTheFloorAsksForAnUnstalledRestart)
{
    auto outcome = stableLoop(0.01F);
    int calls = 0;
    // The stall holds twice more, then the device reports an unstalled span.
    const auto timeOnce = [&calls](ExecutionTiming& timing) -> Error {
        timing.elapsedMs = 0.01F;
        timing.quality = ++calls <= 2 ? TimingQuality::DEVICE_ONLY : TimingQuality::UNSTALLED;
        return {};
    };
    extendToTimedFloor(outcome, TimedFloor{1.0, 10000}, /*stalled=*/true, timeOnce);
    EXPECT_TRUE(outcome.restartUnstalled);
    EXPECT_EQ(outcome.restartReason, hipdnn_frontend::autotune::StallRestartReason::STALL_DECLINED);
    EXPECT_FALSE(outcome.benchmarkFailed);
    EXPECT_EQ(calls, 3);
}

TEST(TestTimedFloor, AFailedSampleDuringTheFloorFailsTheMeasurement)
{
    auto outcome = stableLoop(0.01F);
    const auto timeOnce = [](ExecutionTiming&) -> Error {
        return {hipdnn_frontend::ErrorCode::HIPDNN_BACKEND_ERROR, "device lost"};
    };
    extendToTimedFloor(outcome, TimedFloor{1.0, 10000}, /*stalled=*/false, timeOnce);
    EXPECT_TRUE(outcome.benchmarkFailed);
    EXPECT_NE(outcome.errorMessage.find("device lost"), std::string::npos);
}

TEST(TestTimedFloor, NegativeReadingsAtASteadyRateAreRetriedUntilTheFloorIsReached)
{
    // The stalled pass too: a fixed budget of two would restart this floor unstalled.
    for(const bool stalled : {false, true})
    {
        SCOPED_TRACE(stalled ? "stalled" : "unstalled");
        auto outcome = stableLoop(0.25F);
        int calls = 0;
        extendToTimedFloor(outcome,
                           TimedFloor{4.0, 10000},
                           stalled,
                           EveryThirdNegativeTimer{0.25F, stalled, &calls});
        // 13 more 0.25 timings reach 4 ms; calls 3, 6, ..., 18 read negative.
        EXPECT_FALSE(outcome.benchmarkFailed);
        EXPECT_FALSE(outcome.restartUnstalled);
        EXPECT_EQ(outcome.timings.size(), 16U);
        EXPECT_EQ(calls, 19);
        EXPECT_EQ(outcome.discardedNegativeSamples, 6);
        EXPECT_DOUBLE_EQ(timedTotalMs(outcome.timings), 4.0);
    }
}

TEST(TestTimedFloor, MoreNegativeReadingsThanSlotsRestartAStalledFloorAndFailAnUnstalledOne)
{
    for(const bool stalled : {true, false})
    {
        SCOPED_TRACE(stalled ? "stalled" : "unstalled");
        auto outcome = stableLoop(0.01F);
        int calls = 0;
        const auto alwaysNegative = [&calls, stalled](ExecutionTiming& timing) -> Error {
            ++calls;
            timing.elapsedMs = -0.5F;
            timing.quality = stalled ? TimingQuality::DEVICE_ONLY : TimingQuality::UNSTALLED;
            return {};
        };
        // A cap of 10 leaves 7 slots past the loop's 3 timings, so 7 retries.
        extendToTimedFloor(outcome, TimedFloor{1.0, 10}, stalled, alwaysNegative);
        EXPECT_EQ(calls, 8);
        EXPECT_EQ(outcome.timings.size(), 3U);
        EXPECT_EQ(outcome.discardedNegativeSamples, 7);
        EXPECT_EQ(outcome.restartUnstalled, stalled);
        EXPECT_EQ(outcome.benchmarkFailed, !stalled);
        if(stalled)
        {
            EXPECT_EQ(outcome.restartReason,
                      hipdnn_frontend::autotune::StallRestartReason::NEGATIVE_BUDGET_EXHAUSTED);
        }
    }
}

TEST(TestTimedFloor, AFailedOrRestartingLoopIsNotExtended)
{
    for(const bool failed : {true, false})
    {
        TimedRunOutcome outcome;
        outcome.benchmarkFailed = failed;
        outcome.restartUnstalled = !failed;
        int calls = 0;
        extendToTimedFloor(
            outcome, TimedFloor{1.0, 10000}, /*stalled=*/true, SteadyTimer{0.01F, &calls});
        EXPECT_EQ(calls, 0);
        EXPECT_TRUE(outcome.timings.empty());
    }
}

TEST(TestTimedFloor, AnImmediateMeasurementThatHoldsTheStallIsFlooredDeviceOnly)
{
    int stalledCalls = 0;
    int unstalledCalls = 0;
    const auto [outcome, quality] = measureImmediate(100,
                                                     3,
                                                     0.05F,
                                                     TimedFloor{2.0, 10000},
                                                     SteadyTimer{0.25F, &stalledCalls},
                                                     SteadyTimer{0.25F, &unstalledCalls});
    EXPECT_EQ(quality, TimingQuality::DEVICE_ONLY);
    EXPECT_EQ(stalledCalls, 8);
    EXPECT_EQ(unstalledCalls, 0);
    EXPECT_EQ(outcome.timings.size(), 8U);
    EXPECT_DOUBLE_EQ(timedTotalMs(outcome.timings), 2.0);
}

TEST(TestTimedFloor, AStallDeclinedDuringTheFloorIsMeasuredAgainUnstalledToTheFloor)
{
    int stalledCalls = 0;
    // The stall holds for the loop and one floor sample, then the device reports unstalled.
    const auto timeDeviceOnly = [&stalledCalls](ExecutionTiming& timing) -> Error {
        timing.elapsedMs = 0.25F;
        timing.quality
            = ++stalledCalls <= 4 ? TimingQuality::DEVICE_ONLY : TimingQuality::UNSTALLED;
        return {};
    };
    int unstalledCalls = 0;
    const auto timeUnstalled = [&unstalledCalls](ExecutionTiming& timing) -> Error {
        ++unstalledCalls;
        timing.elapsedMs = 0.25F;
        timing.quality = TimingQuality::UNSTALLED;
        return {};
    };
    const auto [outcome, quality]
        = measureImmediate(100, 3, 0.05F, TimedFloor{2.0, 10000}, timeDeviceOnly, timeUnstalled);
    EXPECT_EQ(quality, TimingQuality::UNSTALLED);
    EXPECT_EQ(stalledCalls, 5);
    // The unstalled pass is floored too: its 3 loop timings and 5 more reach 2 ms.
    EXPECT_EQ(unstalledCalls, 8);
    EXPECT_EQ(outcome.timings.size(), 8U);
    EXPECT_FALSE(outcome.restartUnstalled);
    EXPECT_FALSE(outcome.benchmarkFailed);
    EXPECT_DOUBLE_EQ(timedTotalMs(outcome.timings), 2.0);
}

} // namespace
} // namespace hipdnn_bench
