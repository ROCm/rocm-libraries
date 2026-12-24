/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#ifndef HIPTENSOR_TEST_BENCH_UTILS_HPP
#define HIPTENSOR_TEST_BENCH_UTILS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>
#include <hiptensor/internal/hiptensor_utility.hpp>

#include "common.hpp"

// minBenchMs() and setMinBenchMs(), stored with the command line options
#include "llvm/command_line_parser.hpp"

namespace hiptensor
{
    namespace test
    {
        // Summary of the per-call times of a timed loop, in milliseconds.
        struct TimingStats
        {
            double  meanMs     = 0.0;
            double  medianMs   = 0.0;
            double  minMs      = 0.0;
            double  maxMs      = 0.0;
            double  stdevMs    = 0.0; // sample standard deviation, 0 for one call
            int32_t iterations = 0;
        };

        TimingStats summarizeTimings(std::vector<float> const& timesMs);

        // Upper bound on the number of timed calls, whatever --hot_runs or --min_bench_ms asks
        // for: every call of a batch keeps one event alive until the batch ends.
        constexpr int32_t kMaxTimedIterations = 10000;

        // Runs `launch` coldRuns times untimed, then at least hotRuns times (up to
        // kMaxTimedIterations) with an event before and after every call, until the timed calls
        // add up to minMs. Returns the statistics of the per-call times. `launch` enqueues one
        // call on `stream`.
        template <typename Launch>
        TimingStats timeLaunches(Launch&&    launch,
                                 int32_t     coldRuns,
                                 int32_t     hotRuns,
                                 double      minMs,
                                 hipStream_t stream = nullptr);

        // The backend that serves a plan and the kernel it selected, as reported by the plan.
        // Commas in the kernel name are replaced so that it fits in one CSV field.
        struct PlanKernelInfo
        {
            std::string backend    = "n/a";
            std::string kernelName = "n/a";
        };

        PlanKernelInfo planKernelInfo(hiptensorPlan_t plan);

        // Creates a plan and measures the host time hiptensorCreatePlan takes, kernel
        // selection included.
        hiptensorStatus_t createPlanTimed(hiptensorHandle_t                    handle,
                                          hiptensorPlan_t*                     plan,
                                          const hiptensorOperationDescriptor_t desc,
                                          const hiptensorPlanPreference_t      pref,
                                          uint64_t                             workspaceSizeLimit,
                                          double&                              planMs);

        // True when the last mode of a packed tensor is its fastest: a row-major layout, or the
        // default layout when the library's default strides are row major.
        bool isRowMajor(hiptensorMemoryLayout_t memoryLayout);

        // Class of an elementwise problem, from the mode order of an input and of the output
        // (first mode fastest, or last when rowMajor), as in the HPTT permutation benchmark:
        // "identity", "stride1-kept" (same fastest mode), "reversed" (the inverse order) or
        // "general".
        std::string permutationClass(std::vector<int> const& inModes,
                                     std::vector<int> const& outModes,
                                     bool                    rowMajor = false);

        // Class of a reduction from the modes of its input and output (first mode fastest, or
        // last when rowMajor): "full" (to a scalar), "fastest-kept" (the fastest input mode is
        // an output mode) or "fastest-reduced".
        std::string reductionClass(std::vector<int> const& inModes,
                                   std::vector<int> const& outModes,
                                   bool                    rowMajor = false);

        // Benchmark columns shared by every test: header names and values, appended after the
        // existing columns of each test's CSV row.
        struct BenchReport
        {
            PlanKernelInfo kernel;
            double         planMs = 0.0;
            TimingStats    timing;
            uint64_t       footprintBytes = 0; // device bytes of all operands of one call
            std::string    problemClass   = "n/a";
        };

        std::ostream& printBenchHeader(std::ostream& stream);
        std::ostream& printBenchColumns(std::ostream& stream, BenchReport const& report);
        std::ostream& printBenchColumnsSkipped(std::ostream& stream);

        //////////////////////////////////////////////////////////////////////////////////
        // Implementation

        template <typename Launch>
        TimingStats timeLaunches(
            Launch&& launch, int32_t coldRuns, int32_t hotRuns, double minMs, hipStream_t stream)
        {
            for(int32_t i = 0; i < coldRuns; ++i)
            {
                launch();
            }

            // Calls run in batches. events[i] is recorded before call i of a batch and
            // events[i + 1] after it, so the calls of a batch are timed back to back and their
            // mean equals the batch's total time over its count. The events are created before
            // the batch is enqueued, and each batch starts on an event of its own, so neither
            // event creation nor the host work between batches (synchronizing and estimating
            // the next batch) is timed.
            std::vector<float> timesMs;
            int32_t            target  = std::clamp<int32_t>(hotRuns, 1, kMaxTimedIterations);
            int32_t            done    = 0;
            double             totalMs = 0.0;
            while(true)
            {
                std::vector<hipEvent_t> events(target - done + 1);
                for(auto& event : events)
                {
                    CHECK_HIP_ERROR(hipEventCreate(&event));
                }

                CHECK_HIP_ERROR(hipEventRecord(events.front(), stream));
                for(size_t i = 1; i < events.size(); ++i)
                {
                    launch();
                    CHECK_HIP_ERROR(hipEventRecord(events[i], stream));
                }
                CHECK_HIP_ERROR(hipEventSynchronize(events.back()));

                float batchMs = 0.0f;
                CHECK_HIP_ERROR(hipEventElapsedTime(&batchMs, events.front(), events.back()));
                totalMs += batchMs;
                for(size_t i = 1; i < events.size(); ++i)
                {
                    float callMs = 0.0f;
                    CHECK_HIP_ERROR(hipEventElapsedTime(&callMs, events[i - 1], events[i]));
                    timesMs.push_back(callMs);
                }
                for(auto event : events)
                {
                    CHECK_HIP_ERROR(hipEventDestroy(event));
                }
                done = target;

                if(totalMs >= minMs || done >= kMaxTimedIterations)
                {
                    break;
                }

                // Estimate how many more calls reach minMs, from the mean so far.
                double perCall   = std::max(totalMs / done, 1e-6);
                double remaining = (minMs - totalMs) / perCall;
                target           = static_cast<int32_t>(std::min<double>(
                    kMaxTimedIterations, done + std::max(1.0, std::ceil(remaining))));
            }

            return summarizeTimings(timesMs);
        }

    } // namespace test
} // namespace hiptensor

#endif // HIPTENSOR_TEST_BENCH_UTILS_HPP
