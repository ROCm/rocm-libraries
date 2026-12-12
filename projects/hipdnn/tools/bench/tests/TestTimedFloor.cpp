// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file TestTimedFloor.cpp
 * @brief `--collect-immediate` measurement and its JSON: the stability loop measures to the
 * `--min-timed-ms` floor, stalled and, when the stall cannot hold, again unstalled; a zero
 * floor writes the line as before the floor existed. How the loop meets the floor is tested
 * with runUntilStable in the frontend's TestAutotune.
 */

#include <gtest/gtest.h>

#include <hipdnn_bench/TimedFloor.hpp>

#include <string>
#include <utility>
#include <vector>

namespace hipdnn_bench
{
namespace
{

using hipdnn_frontend::Error;
using hipdnn_frontend::ExecutionTiming;
using hipdnn_frontend::TimingQuality;

/// Times every call at @p elapsedMs in @p quality, and counts calls.
struct SteadyTimer
{
    float elapsedMs;
    int* calls;
    TimingQuality quality = TimingQuality::DEVICE_ONLY;

    Error operator()(ExecutionTiming& timing) const
    {
        ++*calls;
        timing.elapsedMs = elapsedMs;
        timing.quality = quality;
        return {};
    }
};

/// Times @p validCalls calls at 0.01 ms device-only, then reports the device lost.
struct FailingTimer
{
    int validCalls;
    int* calls;

    Error operator()(ExecutionTiming& timing) const
    {
        if(++*calls > validCalls)
        {
            return {hipdnn_frontend::ErrorCode::HIPDNN_BACKEND_ERROR, "device lost"};
        }
        timing.elapsedMs = 0.01F;
        timing.quality = TimingQuality::DEVICE_ONLY;
        return {};
    }
};

/// The bench's stability settings (window 3, CoV 0.05, 100 samples) with @p floor.
ImmediateSettings settingsWith(const TimedFloor& floor)
{
    return {100, 3, 0.05F, floor};
}

/// A collection line as the bench starts it: invalid, with the settings it measures under.
nlohmann::json startedLine(const ImmediateSettings& settings)
{
    nlohmann::json line = {{"is_valid", false}};
    writeImmediateSettings(line, settings);
    return line;
}

TEST(TestTimedFloor, AnImmediateMeasurementThatHoldsTheStallIsFlooredDeviceOnly)
{
    int stalledCalls = 0;
    int unstalledCalls = 0;
    const auto [outcome, quality] = measureImmediate(settingsWith({2.0, 10000}),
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
    const auto [outcome, quality]
        = measureImmediate(settingsWith({2.0, 10000}),
                           timeDeviceOnly,
                           SteadyTimer{0.25F, &unstalledCalls, TimingQuality::UNSTALLED});
    EXPECT_EQ(quality, TimingQuality::UNSTALLED);
    EXPECT_EQ(stalledCalls, 5);
    // The unstalled pass is floored too: its 3 loop timings and 5 more reach 2 ms.
    EXPECT_EQ(unstalledCalls, 8);
    EXPECT_EQ(outcome.timings.size(), 8U);
    EXPECT_FALSE(outcome.restartUnstalled);
    EXPECT_FALSE(outcome.benchmarkFailed);
    EXPECT_DOUBLE_EQ(timedTotalMs(outcome.timings), 2.0);
}

TEST(TestTimedFloor, SettingsWithoutAFloorAreWrittenAsBefore)
{
    nlohmann::json written;
    writeImmediateSettings(written, settingsWith({0.0, 10000}));
    const nlohmann::json expected = {{"selection_mode", "immediate"},
                                     {"timing_statistic", "robustMeanMs"},
                                     {"robustMeanMs", nullptr},
                                     {"warmup_iterations", 0},
                                     {"iterations", 0},
                                     {"converged", false},
                                     {"max_iterations", 100},
                                     {"stability_window", 3},
                                     {"stability_threshold", 0.05F}};
    EXPECT_EQ(written.dump(), expected.dump());
}

TEST(TestTimedFloor, SettingsWithAFloorRecordIt)
{
    nlohmann::json written;
    writeImmediateSettings(written, settingsWith({2.5, 400}));
    EXPECT_DOUBLE_EQ(written.at("min_timed_ms").get<double>(), 2.5);
    EXPECT_EQ(written.at("max_timed_iterations").get<int>(), 400);
    EXPECT_EQ(written.at("max_iterations").get<int>(), 100);
}

TEST(TestTimedFloor, AZeroFloorMeasurementIsWrittenAsBefore)
{
    const auto settings = settingsWith({});
    auto written = startedLine(settings);
    int calls = 0;
    int unstalledCalls = 0;
    const auto failure = writeImmediateMeasurement(
        written, settings, SteadyTimer{0.01F, &calls}, SteadyTimer{0.01F, &unstalledCalls});
    ASSERT_FALSE(failure.has_value());
    EXPECT_EQ(calls, 3);

    const std::vector<float> timings(3, 0.01F);
    auto expected = startedLine(settings);
    expected.update(
        {{"timing_quality", "device_only"},
         {"iterations", 3},
         {"converged", true},
         {"robustMeanMs", hipdnn_data_sdk::utilities::detail::robustMean(timings)},
         {"min_time_ms", 0.01F},
         {"avg_time_ms", hipdnn_data_sdk::utilities::detail::mean(timings)},
         {"stddev_ms", hipdnn_data_sdk::utilities::detail::stddev(timings)},
         {"is_valid", true},
         {"numerically_valid", nullptr},
         {"validation",
          "no_reference: engine-immediate collection times one selection, so there is no "
          "second candidate to cross-check it against"}});
    EXPECT_EQ(written.dump(), expected.dump());
}

TEST(TestTimedFloor, AFlooredMeasurementIsTimedToTheFloorAndWritesItsTotal)
{
    const auto settings = settingsWith({2.0, 10000});
    auto written = startedLine(settings);
    int calls = 0;
    int unstalledCalls = 0;
    const auto failure = writeImmediateMeasurement(
        written, settings, SteadyTimer{0.25F, &calls}, SteadyTimer{0.25F, &unstalledCalls});
    ASSERT_FALSE(failure.has_value());
    EXPECT_EQ(calls, 8);
    EXPECT_EQ(written.at("timing_quality").get<std::string>(), "device_only");
    EXPECT_EQ(written.at("iterations").get<int>(), 8);
    EXPECT_TRUE(written.at("converged").get<bool>());
    EXPECT_DOUBLE_EQ(written.at("timed_total_ms").get<double>(), 2.0);
    EXPECT_FLOAT_EQ(written.at("avg_time_ms").get<float>(), 0.25F);
    EXPECT_DOUBLE_EQ(written.at("min_timed_ms").get<double>(), 2.0);
    EXPECT_EQ(written.at("max_timed_iterations").get<int>(), 10000);
    EXPECT_TRUE(written.at("is_valid").get<bool>());
}

TEST(TestTimedFloor, AMeasurementTheStallCannotHoldIsWrittenUnstalled)
{
    const auto settings = settingsWith({1.0, 10000});
    auto written = startedLine(settings);
    int declinedCalls = 0;
    int unstalledCalls = 0;
    const auto failure
        = writeImmediateMeasurement(written,
                                    settings,
                                    SteadyTimer{0.25F, &declinedCalls, TimingQuality::UNSTALLED},
                                    SteadyTimer{0.25F, &unstalledCalls, TimingQuality::UNSTALLED});
    ASSERT_FALSE(failure.has_value());
    EXPECT_EQ(declinedCalls, 1);
    EXPECT_EQ(unstalledCalls, 4);
    EXPECT_EQ(written.at("timing_quality").get<std::string>(), "unstalled");
    EXPECT_EQ(written.at("iterations").get<int>(), 4);
    EXPECT_DOUBLE_EQ(written.at("timed_total_ms").get<double>(), 1.0);
    EXPECT_TRUE(written.at("is_valid").get<bool>());
}

TEST(TestTimedFloor, AFailedMeasurementWritesNoStatisticsAndStaysInvalid)
{
    // The loop's first sample fails without a floor; with one, a floor sample fails after the
    // loop converged on 3 and the floor took 1 more.
    for(const auto& [minTimedMs, validCalls] : {std::pair{0.0, 0}, std::pair{1.0, 4}})
    {
        SCOPED_TRACE(minTimedMs);
        const auto settings = settingsWith({minTimedMs, 10000});
        auto written = startedLine(settings);
        int calls = 0;
        int unstalledCalls = 0;
        const auto failure = writeImmediateMeasurement(written,
                                                       settings,
                                                       FailingTimer{validCalls, &calls},
                                                       SteadyTimer{0.25F, &unstalledCalls});
        ASSERT_TRUE(failure.has_value());
        EXPECT_NE(failure->find("device lost"), std::string::npos);
        EXPECT_EQ(calls, validCalls + 1);
        EXPECT_EQ(unstalledCalls, 0);
        EXPECT_FALSE(written.at("is_valid").get<bool>());
        EXPECT_TRUE(written.at("robustMeanMs").is_null());
        EXPECT_EQ(written.at("iterations").get<int>(), validCalls);
        EXPECT_FALSE(written.at("converged").get<bool>());
        for(const char* statistic :
            {"min_time_ms", "avg_time_ms", "stddev_ms", "timed_total_ms", "numerically_valid"})
        {
            EXPECT_FALSE(written.contains(statistic)) << statistic;
        }
    }
}

} // namespace
} // namespace hipdnn_bench
