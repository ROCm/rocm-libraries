// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <hipdnn_data_sdk/utilities/TimingStatistics.hpp>
#include <hipdnn_frontend/autotune/TimedRunLoop.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <numeric>
#include <vector>

namespace hipdnn_bench
{

/// A floor on the time an immediate collection spends timing, so a short kernel is not
/// labelled from the three samples that satisfied the stability window by chance.
/// `minTimedMs` 0 leaves the stability loop's samples as they are.
struct TimedFloor
{
    double minTimedMs = 0.0;
    /// Ceiling on all timings of one measurement, so a device that never accumulates
    /// `minTimedMs` (or reads near zero) cannot keep the loop going forever.
    int maxTimedIterations = 10000;
};

/// The summed duration of @p timings, the quantity the floor bounds from below.
inline double timedTotalMs(const std::vector<float>& timings)
{
    return std::accumulate(timings.begin(), timings.end(), 0.0, [](double sum, float timing) {
        return sum + static_cast<double>(timing);
    });
}

/// Keeps timing after the stability loop until @p outcome's timings add up to
/// `floor.minTimedMs` or number `floor.maxTimedIterations`. @p timeOnce and @p stalled are
/// what the loop measured with, so the extra samples are of the same timing quality.
///
/// Does nothing when the floor is 0 or the loop failed or asked for an unstalled restart.
/// A sample that asks for that restart (the stall could not hold) sets
/// `outcome.restartUnstalled`, so the caller discards the pass and measures again
/// unstalled, as it does for the loop; a failed sample sets `outcome.benchmarkFailed`.
/// `converged` keeps the loop's verdict.
template <typename TimeOnceFn>
void extendToTimedFloor(hipdnn_frontend::autotune::TimedRunOutcome& outcome,
                        const TimedFloor& floor,
                        bool stalled,
                        TimeOnceFn&& timeOnce)
{
    namespace detail = hipdnn_frontend::autotune::detail;
    const int slots = floor.maxTimedIterations - static_cast<int>(outcome.timings.size());
    if(floor.minTimedMs <= 0.0 || outcome.benchmarkFailed || outcome.restartUnstalled || slots <= 0)
    {
        return;
    }
    // The loop's stalled budget is a fixed 2 for a handful of samples, but the floor can
    // add up to `slots` more and the Windows HIP runtime reads negative at a steady rate
    // (see negativeReadingRetryBudget in TimedRunLoop.hpp). A fixed budget would restart a
    // long stalled floor unstalled, and so label it host-inclusive, almost every time. Scale
    // the budget with the slots in both passes: a stalled floor still restarts once more of
    // its readings are negative than it has slots, and attempts stay under twice `slots`.
    const int retryBudget = detail::negativeReadingRetryBudget(slots, /*stalled=*/false);
    int extraAttemptsRemaining = retryBudget;
    double total = timedTotalMs(outcome.timings);
    while(total < floor.minTimedMs
          && static_cast<int>(outcome.timings.size()) < floor.maxTimedIterations)
    {
        hipdnn_frontend::ExecutionTiming timing;
        const auto measured = detail::measureOneSample(timeOnce,
                                                       stalled,
                                                       static_cast<int>(outcome.timings.size()),
                                                       extraAttemptsRemaining,
                                                       timing,
                                                       outcome.restartReason,
                                                       outcome.errorMessage);
        if(measured == detail::MeasureOutcome::RESTART_UNSTALLED)
        {
            outcome.restartUnstalled = true;
            break;
        }
        if(measured == detail::MeasureOutcome::FAILED)
        {
            outcome.benchmarkFailed = true;
            break;
        }
        outcome.timings.push_back(*timing.elapsedMs);
        outcome.finalQuality = timing.quality;
        total += static_cast<double>(*timing.elapsedMs);
    }
    outcome.discardedNegativeSamples += retryBudget - extraAttemptsRemaining;
}

/// One immediate measurement and the timing quality its timings have.
struct ImmediateMeasurement
{
    hipdnn_frontend::autotune::TimedRunOutcome outcome;
    hipdnn_frontend::TimingQuality quality = hipdnn_frontend::TimingQuality::DEVICE_ONLY;
};

/// Immediate collection's measurement: the stability loop, then @p floor with the same
/// timing function, stalled with @p timeDeviceOnly. A stall that fails, in the loop or in
/// the floor's extra samples, discards that pass, and the measurement is taken again
/// unstalled with @p timeUnstalled, floor included, as the runtime re-measures.
template <typename DeviceOnlyFn, typename UnstalledFn>
ImmediateMeasurement measureImmediate(int maxIterations,
                                      int windowSize,
                                      float stability,
                                      const TimedFloor& floor,
                                      DeviceOnlyFn&& timeDeviceOnly,
                                      UnstalledFn&& timeUnstalled)
{
    const auto measure = [&](bool stalled, auto& timeOnce) {
        auto measured = hipdnn_frontend::autotune::detail::runUntilStable(
            maxIterations, windowSize, stability, stalled, timeOnce, [](int, float, float, bool) {
            });
        extendToTimedFloor(measured, floor, stalled, timeOnce);
        return measured;
    };
    ImmediateMeasurement result{measure(/*stalled=*/true, timeDeviceOnly)};
    if(result.outcome.restartUnstalled)
    {
        result.quality = hipdnn_frontend::TimingQuality::UNSTALLED;
        result.outcome = measure(/*stalled=*/false, timeUnstalled);
    }
    return result;
}

/// The floor an immediate collection line was measured under. Written only for a nonzero
/// floor, so a collection without one reads as it did before the floor existed.
inline void writeTimedFloorSettings(nlohmann::json& output, const TimedFloor& floor)
{
    if(floor.minTimedMs > 0.0)
    {
        output["min_timed_ms"] = floor.minTimedMs;
        output["max_timed_iterations"] = floor.maxTimedIterations;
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

} // namespace hipdnn_bench
