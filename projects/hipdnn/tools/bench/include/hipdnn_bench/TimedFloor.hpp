// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <hipdnn_data_sdk/utilities/TimingStatistics.hpp>
#include <hipdnn_frontend/autotune/TimedRunLoop.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace hipdnn_bench
{

/// A floor on the time an immediate collection spends timing, so a short kernel is not
/// labelled from the three samples that satisfied the stability window by chance.
/// `minTimedMs` 0 leaves the stability loop's samples as they are. The stability loop
/// measures to it (see runUntilStable).
using TimedFloor = hipdnn_frontend::autotune::detail::TimedFloor;
using hipdnn_frontend::autotune::detail::timedTotalMs;

/// What an immediate collection measures with: the stability loop's settings and its floor.
struct ImmediateSettings
{
    int maxIterations = 0;
    int windowSize = 0;
    float stability = 0.0F;
    TimedFloor floor;
};

/// One immediate measurement and the timing quality its timings have.
struct ImmediateMeasurement
{
    hipdnn_frontend::autotune::TimedRunOutcome outcome;
    hipdnn_frontend::TimingQuality quality = hipdnn_frontend::TimingQuality::DEVICE_ONLY;
};

/// Immediate collection's measurement: the stability loop to the settings' floor, stalled
/// with @p timeDeviceOnly. A stall that fails, in the loop or in the floor's extra samples,
/// discards that pass, and the measurement is taken again unstalled with @p timeUnstalled,
/// floor included, as the runtime re-measures.
template <typename DeviceOnlyFn, typename UnstalledFn>
ImmediateMeasurement measureImmediate(const ImmediateSettings& settings,
                                      DeviceOnlyFn&& timeDeviceOnly,
                                      UnstalledFn&& timeUnstalled)
{
    const auto measure = [&](bool stalled, auto& timeOnce) {
        return hipdnn_frontend::autotune::detail::runUntilStable(
            settings.maxIterations,
            settings.windowSize,
            settings.stability,
            stalled,
            timeOnce,
            [](int, float, float, bool) {},
            settings.floor);
    };
    ImmediateMeasurement result{measure(/*stalled=*/true, timeDeviceOnly)};
    if(result.outcome.restartUnstalled)
    {
        result.quality = hipdnn_frontend::TimingQuality::UNSTALLED;
        result.outcome = measure(/*stalled=*/false, timeUnstalled);
    }
    return result;
}

/// The settings an immediate collection line is measured under, with the measurement's
/// fields at their unmeasured values. The floor is written only when nonzero, so a
/// collection without one reads as it did before the floor existed.
inline void writeImmediateSettings(nlohmann::json& output, const ImmediateSettings& settings)
{
    output.update({{"selection_mode", "immediate"},
                   {"timing_statistic", "robustMeanMs"},
                   {"robustMeanMs", nullptr},
                   {"warmup_iterations", 0},
                   {"iterations", 0},
                   {"converged", false},
                   {"max_iterations", settings.maxIterations},
                   {"stability_window", settings.windowSize},
                   {"stability_threshold", settings.stability}});
    if(settings.floor.minTimedMs > 0.0)
    {
        output["min_timed_ms"] = settings.floor.minTimedMs;
        output["max_timed_iterations"] = settings.floor.maxTimedIterations;
    }
}

/// The statistics of a measurement's nonempty @p timings, every one of them counted, and,
/// under a nonzero floor, their sum as `timed_total_ms`.
inline void writeTimingStatistics(nlohmann::json& output,
                                  const std::vector<float>& timings,
                                  const TimedFloor& floor)
{
    output["robustMeanMs"] = hipdnn_data_sdk::utilities::detail::robustMean(timings);
    output["min_time_ms"] = *std::min_element(timings.begin(), timings.end());
    output["avg_time_ms"] = hipdnn_data_sdk::utilities::detail::mean(timings);
    output["stddev_ms"] = hipdnn_data_sdk::utilities::detail::stddev(timings);
    if(floor.minTimedMs > 0.0)
    {
        output["timed_total_ms"] = timedTotalMs(timings);
    }
}

/// Takes the immediate measurement (see measureImmediate) and writes it to @p output: its
/// timing quality, sample count and convergence, then, unless it failed, its statistics and
/// `is_valid` true. Returns the failure's message, with no statistics written and `is_valid`
/// left as it was.
template <typename DeviceOnlyFn, typename UnstalledFn>
std::optional<std::string> writeImmediateMeasurement(nlohmann::json& output,
                                                     const ImmediateSettings& settings,
                                                     DeviceOnlyFn&& timeDeviceOnly,
                                                     UnstalledFn&& timeUnstalled)
{
    const auto [outcome, quality] = measureImmediate(settings, timeDeviceOnly, timeUnstalled);
    output["timing_quality"]
        = quality == hipdnn_frontend::TimingQuality::DEVICE_ONLY ? "device_only" : "unstalled";
    output["iterations"] = outcome.timings.size();
    output["converged"] = outcome.converged;
    if(outcome.benchmarkFailed)
    {
        return outcome.errorMessage;
    }
    writeTimingStatistics(output, outcome.timings, settings.floor);
    // `is_valid` means a measurement was obtained, never numerical correctness (RFC 0019 §8.1).
    output["is_valid"] = true;
    // RFC 0019 §13.2: one selection has nothing to cross-check against, so record null rather
    // than omit the field (an absent field may be defaulted to "valid").
    output["numerically_valid"] = nullptr;
    output["validation"] = "no_reference: engine-immediate collection times one selection, "
                           "so there is no second candidate to cross-check it against";
    return std::nullopt;
}

} // namespace hipdnn_bench
