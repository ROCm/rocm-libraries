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
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>
#include <hiptensor/internal/hiptensor_utility.hpp>

#include <data_types.hpp>

#include "common.hpp"
#include "frequency_monitor.hpp"

// minBenchMs() and setMinBenchMs(), stored with the command line options
#include "llvm/command_line_parser.hpp"

namespace hiptensor
{
    namespace test
    {
        // GPU clocks sampled during the timed calls (HIPTENSOR_BENCH_FREQ), in MHz, 0 where
        // nothing was sampled. See frequency_monitor.hpp.
        struct ClockReport
        {
            std::vector<double> averageEngine; // per XCD
            std::vector<double> medianEngine; // per XCD
            double              lowestAverageEngine = 0.0; // of the XCDs that reported one
            double              lowestMedianEngine  = 0.0;
            double              averageMemory       = 0.0;
            double              medianMemory        = 0.0;
        };

        // The clocks the monitor sampled during its last run
        ClockReport readClocks();

        // Summary of the per-call times of a timed loop, in milliseconds.
        struct TimingStats
        {
            double  meanMs     = 0.0;
            double  medianMs   = 0.0;
            double  minMs      = 0.0;
            double  maxMs      = 0.0;
            double  stdevMs    = 0.0; // sample standard deviation, 0 for one call
            int32_t iterations = 0;
            ClockReport clocks; // sampled during the timed calls, when enabled
        };

        TimingStats summarizeTimings(std::vector<float> const& timesMs);

        // Upper bound on the number of timed calls, whatever --hot_runs or --min_bench_ms asks
        // for: every call of a batch keeps one event alive until the batch ends.
        constexpr int32_t kMaxTimedIterations = 10000;

        // Runs `launch` coldRuns times untimed, then at least hotRuns times (up to
        // kMaxTimedIterations) with an event before and after every call, until the timed calls
        // add up to minMs. Returns the statistics of the per-call times. `launch(call)` enqueues
        // call number `call` (0 for the first cold call) on `stream`; with cache flushing it
        // selects the operand copy.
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

        // Plan cache file (--plan_cache_file). Brute-force kernel selection
        // (HIPTENSOR_ALGO_DEFAULT) times every candidate kernel, which can take much longer than
        // the benchmark itself. A handle's plan cache keeps the kernel selected for a problem, and
        // the file keeps it across handles and runs, so each problem is selected once per GPU and
        // build. A kernel the build does not have is selected again, but a kernel the build still
        // has is kept even when a newer one would be faster: use one file per build (as
        // hiptensor_bench.py does) and one client per file at a time.

        // Plan cache lines of a handle with a plan cache file: room for every problem of a run.
        constexpr uint32_t kBenchPlanCacheLines = 1u << 16;

        // With a plan cache file, enlarges the plan cache of a new handle and reads the file into
        // it, when the file exists. Warns when it cannot.
        void readPlanCache(hiptensorHandle_t handle);

        // With a plan cache file, writes the plan cache of the handle to it: the lines it read and
        // the kernels selected since (a contraction's kernel is cached when it first runs).
        void writePlanCache(hiptensorHandle_t handle);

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

        // Cache flushing (--flush_batch_count, --flush_memory_size), as in rocblas-bench and
        // hipblas-bench. With operands that fit in the caches, back-to-back calls measure cache
        // rather than memory bandwidth. The timing loop then cycles through copies of the
        // operands, a different copy on each call, so each copy is evicted before it is used
        // again (Whaley and Castaldo, "Achieving accurate and context-sensitive timing for code
        // optimization").

        // Bytes each copy of an operand starts on
        constexpr size_t kFlushAlignBytes = 256;

        inline size_t flushAlign(size_t bytes)
        {
            return (bytes + kFlushAlignBytes - 1) / kFlushAlignBytes * kFlushAlignBytes;
        }

        // Bytes of a packed tensor
        inline size_t packedBytes(std::vector<int64_t> const& extents, hiptensorDataType_t type)
        {
            size_t elements = 1;
            for(auto extent : extents)
            {
                elements *= static_cast<size_t>(extent);
            }
            return elements * hiptensorDataTypeSize(type);
        }

        // Number of operand copies for operands of `bytes` per call (each aligned to
        // kFlushAlignBytes): --flush_batch_count, or --flush_memory_size over `bytes` rounded
        // up, capped to the copies that fit in nine tenths of the free device memory left after
        // `reserveBytes` (with a warning). 1 when cache flushing is off. `reserveBytes` keeps
        // room for what the calls allocate themselves, as complex contractions do.
        size_t flushCopyCount(std::vector<size_t> const& bytes, size_t reserveBytes = 0);

        // flushCopyCount() for the given options and free device memory (0: unknown, no cap)
        size_t flushCopyCount(std::vector<size_t> const& bytes,
                              uint64_t                   batchCount,
                              uint64_t                   memorySize,
                              size_t                     freeBytes);

        // `copies` copies of the operands of a call, which a timing loop cycles through. Copy 0
        // is the operands themselves; copies 1 to copies - 1 are new device memory holding the
        // operands' contents at construction, each operand starting on a kFlushAlignBytes
        // boundary. Outputs are copied too, so that every copy is a valid set of operands.
        // When the copies cannot be allocated, a warning is printed and only copy 0 is used.
        class RotatingBuffers
        {
        public:
            // operands: device pointer and bytes of each operand of one call
            RotatingBuffers(std::vector<std::pair<void*, size_t>> const& operands, size_t copies);
            ~RotatingBuffers();

            RotatingBuffers(RotatingBuffers const&)            = delete;
            RotatingBuffers& operator=(RotatingBuffers const&) = delete;

            size_t copies() const
            {
                return mCopies;
            }

            // Operand `operand` of copy `call` modulo copies(), so a loop's call number selects
            // the copy directly
            void* get(size_t operand, size_t call) const;

        private:
            std::vector<std::pair<void*, size_t>> mOperands;
            std::vector<size_t>                   mOffsets; // of each operand within a copy
            size_t                                mStride = 0; // bytes of one copy
            size_t                                mCopies = 1;
            char*                                 mData   = nullptr; // copies 1 to mCopies - 1
        };

        // Benchmark columns shared by every test: header names and values, appended after the
        // existing columns of each test's CSV row.
        struct BenchReport
        {
            PlanKernelInfo kernel;
            double         planMs = 0.0;
            TimingStats    timing;
            uint64_t       footprintBytes = 0; // device bytes of all operands of one call
            size_t         operandCopies  = 1; // copies the timing loop cycles through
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
            int32_t call = 0;
            for(int32_t i = 0; i < coldRuns; ++i)
            {
                launch(call++);
            }

            // Clocks are sampled from when the stream reaches the timed calls.
            auto& monitor = getFrequencyMonitor();
            monitor.start(stream);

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
                    launch(call++);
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

            monitor.stop();

            auto stats   = summarizeTimings(timesMs);
            stats.clocks = readClocks();
            return stats;
        }

    } // namespace test
} // namespace hiptensor

#endif // HIPTENSOR_TEST_BENCH_UTILS_HPP
