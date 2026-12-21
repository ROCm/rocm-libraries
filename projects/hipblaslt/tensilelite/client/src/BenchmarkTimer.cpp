/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include "BenchmarkTimer.hpp"
#include "ClientProblemFactory.hpp"
#include "PerformanceReporter.hpp"
#include "ResultReporter.hpp"
#include "TimingInstrumentation.hpp"

#include <TensileLite/Client/hostnumerics/Reference.hpp>

#include <Tensile/hip/HipUtils.hpp>

#include <algorithm>
#include <csignal>
#include <cstddef>
#include <thread>

namespace {
    // Computes total bytes read/written for a GEMM problem instance (A/B reads + D writes),
    // plus additional traffic from optional tensors (C when beta!=0, E, bias, scaling tensors, MX scales).
    // Used for approximate bandwidth reporting in the client logger.
    using namespace TensileLite;
    double computeByteRWForGEMM(const ContractionProblemGemm& gemm)
    {
        double totalBytes = 0.0;

        size_t M = gemm.freeSizeA(0);
        size_t N = gemm.freeSizeB(0);
        size_t K = gemm.boundSize(0);

        // Compute total batch size.
        size_t numBatches = 1;
        for(size_t i = 0; i < gemm.batchIndices().size(); ++i)
            numBatches *= gemm.batchSize(i);

        auto aDtypeInfo = DataTypeInfo::Get(gemm.a().dataType());
        auto bDtypeInfo = DataTypeInfo::Get(gemm.b().dataType());
        auto dDtypeInfo = DataTypeInfo::Get(gemm.d().dataType());

        auto bytesA = multiplyElementSize(M * K * numBatches, aDtypeInfo.elementSize);
        auto bytesB = multiplyElementSize(K * N * numBatches, bDtypeInfo.elementSize);
        auto bytesD = multiplyElementSize(M * N * numBatches, dDtypeInfo.elementSize);

        // Add bytesC if beta is enabled.
        if(gemm.beta() != 0.0)
        {
            auto cDtypeInfo = DataTypeInfo::Get(gemm.c().dataType());
            // Accumulate read bytes from C into totalBytes.
            totalBytes += multiplyElementSize(M * N * numBatches, cDtypeInfo.elementSize);
        }

        // Add E tensor bytes if enabled.
        if(gemm.useE())
        {
          auto eDtypeInfo = DataTypeInfo::Get(gemm.e().dataType());
          totalBytes += multiplyElementSize(M * N * numBatches, eDtypeInfo.elementSize);
        }

        // Add bias vector bytes if enabled.
        if(gemm.useBias() != 0)
            totalBytes += gemm.bias().totalAllocatedBytes();

        // Add scale tensor bytes if enabled.
        if(!gemm.useScaleAB().empty())
        {
            totalBytes += gemm.tensors()[ContractionProblemGemm::TENSOR::SCALEA].totalAllocatedBytes();
            totalBytes += gemm.tensors()[ContractionProblemGemm::TENSOR::SCALEB].totalAllocatedBytes();
        }

        if(gemm.useScaleCD())
        {
            totalBytes += gemm.tensors()[ContractionProblemGemm::TENSOR::SCALEC].totalAllocatedBytes();
            totalBytes += gemm.tensors()[ContractionProblemGemm::TENSOR::SCALED].totalAllocatedBytes();
        }

        if(gemm.useScaleAlphaVec() != 0)
            totalBytes += gemm.scaleAlphaVec().totalAllocatedBytes();


        // Add MX scale tensor bytes if dtype is MX.
        if(gemm.mxTypeA() != rocisa::DataType::None && gemm.mxBlockA() > 0)
        {
            bytesA += gemm.mxsa().totalAllocatedBytes();
        }
        if(gemm.mxTypeB() != rocisa::DataType::None && gemm.mxBlockB() > 0)
        {
            bytesB += gemm.mxsb().totalAllocatedBytes();
        }

        totalBytes += bytesA + bytesB + bytesD;
        return totalBytes;
    }
}


namespace TensileLite
{
    namespace Client
    {
        static_assert(BenchmarkTimer::clock::is_steady, "Clock must be steady.");

        BenchmarkTimer::BenchmarkTimer(po::variables_map const& args,
                                       Hardware const&          hardware,
                                       float                    flushTimeUs)
            : m_numWarmups(args["num-warmups"].as<int>())
            , m_syncAfterWarmups(syncsAfterWarmups(args))
            , m_numBenchmarks(args["num-benchmarks"].as<int>())
            , m_numEnqueuesPerSync(args["num-enqueues-per-sync"].as<int>())
            , m_maxEnqueuesPerSync(args["max-enqueues-per-sync"].as<int>())
            , m_minFlopsPerSync(args["min-flops-per-sync"].as<size_t>())
            , m_numSyncsPerBenchmark(args["num-syncs-per-benchmark"].as<int>())
            , m_hardware(hardware)
            , m_numEnqueuesPerSolution(m_numEnqueuesPerSync * m_numSyncsPerBenchmark)
            , m_useGPUTimer(args["use-gpu-timer"].as<bool>())
            , m_sleepPercent(args["sleep-percent"].as<int>())
            , m_csvExportExtraCols(args["csv-export-extra-cols"].as<bool>())
            , m_nothingTimed(nothingIsTimed(args))
            , m_timeInSolution(0)
            , m_totalGPUTime(0)
            , m_currentBestWarmUpTime(std::numeric_limits<double>::max())
            , m_flushTimeUs(flushTimeUs)
            , m_skip_slow_solution_ratio(args["skip-slow-solution-ratio"].as<float>())
            , m_skip_slow_solution(0)
            , m_skiprun_from_map(0)
            , m_numSolutionSkip(0)
            , m_prob_sol_map(args["prob-sol-map"].as<prob_sol_map>())
        {
        }

        bool BenchmarkTimer::nothingIsTimed(po::variables_map const& args)
        {
            // Mirrors numSyncs() and numEnqueuesPerSync(): the timed loop runs only when both
            // are non-zero. Negative counts and caps cast to a huge size_t, so they time.
            return args["num-syncs-per-benchmark"].as<int>() == 0
                   || args["max-enqueues-per-sync"].as<int>() == 0
                   || (args["num-enqueues-per-sync"].as<int>() == 0
                       && args["min-flops-per-sync"].as<size_t>() == 0);
        }

        bool BenchmarkTimer::syncsAfterWarmups(po::variables_map const& args)
        {
            // The sync only makes sure the warmups have finished before the timed runs start.
            // With nothing timed it protects nothing, so sync-after-warmups is ignored.
            return args["sync-after-warmups"].as<bool>() && !nothingIsTimed(args);
        }

        bool BenchmarkTimer::readsWarmupEvents(po::variables_map const& args)
        {
            return !nothingIsTimed(args) || args["skip-slow-solution-ratio"].as<float>() != 0
                   || syncsAfterWarmups(args);
        }

        bool BenchmarkTimer::needMoreBenchmarkRuns() const
        {
            return m_numBenchmarksRun < m_numBenchmarks;
        }

        void BenchmarkTimer::preBenchmarkRun()
        {
            m_currProblemIdx = -1; // init
        }

        void BenchmarkTimer::postBenchmarkRun()
        {
            m_numBenchmarksRun++;
            m_currProblemIdx = -1; // reset
        }

        void BenchmarkTimer::preProblem(ContractionProblem* const problem)
        {
            ++m_currProblemIdx; // update current prob-idx

            // test if we only have a specific solution to run (When restore-from-log)
            m_probOnlyRunSolIdx = -1;
            if(m_prob_sol_map.count(m_currProblemIdx) != 0)
                m_probOnlyRunSolIdx = m_prob_sol_map.at(m_currProblemIdx);

            m_problem               = problem;
            m_currentBestWarmUpTime = double_millis(std::numeric_limits<double>::max());
            m_numSolutionSkip       = 0;
            m_currSolutionIdx       = -1; // init
        }

        void BenchmarkTimer::postProblem()
        {
            m_currSolutionIdx = -1; // reset
            if(m_numSolutionSkip)
            {
                std::cout << "########################## " << m_numSolutionSkip
                          << " solutions were skipped in total. (Skip Ratio: "
                          << m_skip_slow_solution_ratio << ")##########################"
                          << std::endl;
            }
            else
            {
                // print this as an indication of end-of-problem
                std::cout << "########################## " << std::endl;
            }
        }

        ContractionProblem* BenchmarkTimer::deviceProblem() const
        {
            return m_split ? m_split->sliceProblem(m_problem, 0) : m_problem;
        }

        void BenchmarkTimer::preSolution(ContractionSolution* const solution)
        {
            m_numEnqueuesInSolution = 0;
            m_timeInSolution        = double_millis::zero();
            m_skip_slow_solution    = false;

            ++m_currSolutionIdx; // update current sol-idx
            // When restore-from-log: check if this solution is skipped if it's not the specified one, init this flag as false
            m_skiprun_from_map = false;
            if((m_probOnlyRunSolIdx != -1) && (m_probOnlyRunSolIdx != m_currSolutionIdx))
                m_skiprun_from_map = true;

            m_solution = solution;
            m_projectedPerformance.reset();

            // The results file's extra columns read TilesPerCu and TotalGranularity when TimeUS
            // is reported, so they are reported now. Otherwise only the log rows show these
            // values, and whether a row is printed depends on the verdict, which is reported
            // later (rejection after preSolution, FAILED and INVALID during or after the runs):
            // the reporters that print the row ask for them then.
            if(m_csvExportExtraCols)
                reportProjectedPerformance(*m_reporter);
            else
                m_reporter->setRowValueProvider(
                    [this](ResultReporter& reporter) { reportProjectedPerformance(reporter); });
        }

        ContractionSolution::ProjectedPerformance const& BenchmarkTimer::projectedPerformance()
        {
            if(m_projectedPerformance)
                return *m_projectedPerformance;

            if(auto problem = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
            {
                m_projectedPerformance
                    = m_solution->projectedPerformance(problem->gemms[0], m_hardware);
            }
            else if(auto problem = dynamic_cast<ContractionProblemGemm*>(deviceProblem()))
            {
                m_projectedPerformance = m_solution->projectedPerformance(*problem, m_hardware);
            }
            else
            {
                throw std::runtime_error(
                    "[BenchmarkTimer] Failed to cast problem to any ContractionProblem.");
            }
            return *m_projectedPerformance;
        }

        void BenchmarkTimer::reportProjectedPerformance(ResultReporter& reporter)
        {
            auto const& pp = projectedPerformance();

            reporter.report(ResultKey::Tile0Granularity, pp.granularities.tile0Granularity);
            reporter.report(ResultKey::Tile1Granularity, pp.granularities.tile1Granularity);
            reporter.report(ResultKey::CuGranularity, pp.granularities.cuGranularity);
            reporter.report(ResultKey::WaveGranularity, pp.granularities.waveGranularity);
            reporter.report(ResultKey::TotalGranularity, pp.granularities.totalGranularity);

            reporter.report(ResultKey::NumCus, perf.CUs);
            reporter.report(ResultKey::TilesPerCu, pp.granularities.tilesPerCu);
            reporter.report(ResultKey::MemReadBytes, pp.staticModel.memReadBytes);
            reporter.report(ResultKey::MemWriteBytes, pp.staticModel.memWriteBytesD);
        }

        void BenchmarkTimer::postSolution()
        {
            double timePerEnqueue_us;
            double gflops;
            double gflopsPerCu;
            double bandwidthGbps = 0.0;

            {
                ScopedTimer timer("post_solution_perf_calc");
                bool   sol_is_skipped    = (m_skiprun_from_map || m_skip_slow_solution);
                if(m_nothingTimed && !sol_is_skipped)
                {
                    // Without timed enqueues the calculation below divides a zero time by zero
                    // enqueues, and the resulting NaN carries through every value. That 0/0 is
                    // the default NaN, which has the sign bit set and prints as -nan.
                    timePerEnqueue_us = gflops = gflopsPerCu = bandwidthGbps
                        = -std::numeric_limits<double>::quiet_NaN();
                }
                else
                {
                    timePerEnqueue_us = !sol_is_skipped ? double_micros(m_timeInSolution).count()
                                                                  / m_numEnqueuesInSolution
                                                              - m_flushTimeUs
                                                        : std::numeric_limits<double>::quiet_NaN();

                    double flopCount = 0;
                    if(auto problem = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
                    {
                        for(auto& gemm : problem->gemms)
                            flopCount += gemm.flopCount();
                    }
                    else if(auto problem = dynamic_cast<ContractionProblemGemm*>(m_problem))
                    {
                        flopCount = problem->flopCount();
                    }
                    else
                    {
                        throw std::runtime_error(
                            "[BenchmarkTimer] Failed to cast problem to any ContractionProblem.");
                    }
                    // m_problem is the full problem under --split-devices; the projection is
                    // for one device's slice (see projectedPerformance()).
                    auto const& pp = projectedPerformance();

                    // split-devices: the slices ran concurrently, so the time is the slowest
                    // device and the work is the full problem.
                    gflops      = !sol_is_skipped ? flopCount / (timePerEnqueue_us) / 1000.0 : 0;
                    int tiles   = pp.granularities.tilesPerCu * perf.CUs;
                    int usedCus = std::min(tiles, perf.CUs);
                    gflopsPerCu = gflops / (m_split ? m_split->numSlices() : 1) / usedCus;

                    if(!sol_is_skipped)
                    {
                        double totalBytes = 0.0;
                        if(auto problem = dynamic_cast<ContractionProblemGemm*>(m_problem))
                        {
                            totalBytes = computeByteRWForGEMM(*problem);
                        }
                        else if(auto problem
                                = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
                        {
                            for(const auto& gemm : problem->gemms)
                                totalBytes += computeByteRWForGEMM(gemm);
                        }
                        else
                        {
                            throw std::runtime_error("[BenchmarkTimer] Failed to cast problem to "
                                                     "any ContractionProblem.");
                        }

                        // Calculate total GB/s bandwidth from timePerEnqueue_us and update the report.
                        bandwidthGbps = (totalBytes / timePerEnqueue_us) / (double)1e3;
                    }
                }
            }

            {
                ScopedTimer timer("post_solution_reporting");
                m_reporter->report(ResultKey::TimeUS, timePerEnqueue_us);
                m_reporter->report(ResultKey::SpeedGFlopsPerCu, gflopsPerCu);
                m_reporter->report(ResultKey::SpeedGFlops, gflops);
                m_reporter->report(ResultKey::GbpsBW, bandwidthGbps);
            }

            m_timeInSolution        = double_millis::zero();
            m_numEnqueuesInSolution = 0;
        }

        bool BenchmarkTimer::needMoreRunsInSolution() const
        {
            bool sol_is_skipped = (m_skiprun_from_map || m_skip_slow_solution);
            return m_numEnqueuesInSolution < m_numEnqueuesPerSolution && !sol_is_skipped;
        }

        size_t BenchmarkTimer::numWarmupRuns()
        {
            return m_numWarmups;
        }

        void BenchmarkTimer::setNumWarmupRuns(size_t count)
        {
            if(count < m_numWarmups)
                throw std::runtime_error(concatenate(
                    "Expected at least", m_numWarmups, " warmup runs, got ", count, "."));
        }

        void BenchmarkTimer::preWarmup()
        {
            // When restore-from-log, we only run on the specified solution
            if(m_skiprun_from_map)
                return;
        }

        void BenchmarkTimer::postWarmup(TimingEvents const& startEvents,
                                        TimingEvents const& stopEvents)
        {
            // no need to do the warmup test when:
            // 1. skip_from_map (When restore-from-log) or
            // 2. skip_slow_solution_ratio is not set
            if(m_skiprun_from_map || !m_skip_slow_solution_ratio)
                return;

            double_millis totalTime(0.0);

            // Skip the first warmup event (cold start) when multiple warmups are available
            size_t warmupStartIdx = startEvents.numInvocations() == 1 ? 0 : 1;
            for(size_t d = 0; d < stopEvents.numCards(); d++)
                HIP_CHECK_EXC(hipEventSynchronize(stopEvents.card(d).back().back()));
            for(size_t i = warmupStartIdx; i < startEvents.numInvocations(); i++)
            {
                float launchMs = 0.0f;
                for(size_t d = 0; d < startEvents.numCards(); d++)
                {
                    float enqTime = 0.0f;
                    HIP_CHECK_EXC(hipEventElapsedTime(
                        &enqTime, startEvents.card(d)[i].front(), stopEvents.card(d)[i].back()));
                    launchMs = std::max(launchMs, enqTime);
                }
                totalTime += double_millis(launchMs);
            }
            if(totalTime < m_currentBestWarmUpTime)
                m_currentBestWarmUpTime = totalTime;
            else if(totalTime * m_skip_slow_solution_ratio > m_currentBestWarmUpTime)
            {
                //std::cout << "current fast time " << double_micros(m_currentBestWarmUpTime).count()/m_numWarmups \
                //  << " us, warm up time " << double_micros(totalTime).count()/m_numWarmups << " us"<< std::endl;
                m_skip_slow_solution = true;
                m_numSolutionSkip++;
            }
        }

        void BenchmarkTimer::validateWarmups(std::vector<size_t> const& slots,
                                             TimingEvents const&        startEvents,
                                             TimingEvents const&        stopEvents)
        {
            if(m_syncAfterWarmups && stopEvents.numInvocations() > 0)
            {
                ScopedTimer timer("validate_gpu_sync");
                for(size_t d = 0; d < stopEvents.numCards(); d++)
                    if(!stopEvents.card(d).back().empty())
                        HIP_CHECK_EXC(hipEventSynchronize(stopEvents.card(d).back().back()));
            }
        }

        size_t BenchmarkTimer::numSyncs()
        {
            return m_numSyncsPerBenchmark;
        }

        void BenchmarkTimer::setNumSyncs(size_t count)
        {
            m_numSyncsInBenchmark = count;
        }

        void BenchmarkTimer::preSyncs() {}

        void BenchmarkTimer::postSyncs() {}

        size_t BenchmarkTimer::numEnqueuesPerSync()
        {
            // No need to run when
            // 1. this solution is skip_from_map (restore-from-log) or
            // 2. m_skip_slow_solution
            if(m_skiprun_from_map || m_skip_slow_solution)
                return 0;
            size_t enqueuesByFlops = 0;
            if(m_minFlopsPerSync > 0)
            {
                double flopCount = 0;
                if(auto problem = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
                {
                    for(int i = 0; i < problem->gemms.size(); i++)
                        flopCount += problem->gemms[i].flopCount();
                }
                else if(auto problem = dynamic_cast<ContractionProblemGemm*>(deviceProblem()))
                {
                    // One launch is one device's slice.
                    flopCount = problem->flopCount();
                }
                else
                {
                    throw std::runtime_error(
                        "[BenchmarkTimer] Failed to cast problem to any ContractionProblem.");
                }
                // avoid zero division
                size_t flopsInProblem = flopCount != 0 ? flopCount : 1;
                enqueuesByFlops       = CeilDivide(m_minFlopsPerSync, flopsInProblem);
            }

            return std::min<size_t>(std::max<size_t>(m_numEnqueuesPerSync, enqueuesByFlops),
                                    m_maxEnqueuesPerSync);
        }

        void BenchmarkTimer::setNumEnqueuesPerSync(size_t count)
        {
            m_curNumEnqueuesPerSync = count;
        }

        void BenchmarkTimer::preEnqueues()
        {
            if(!m_useGPUTimer)
            {
                forEachDevice(*m_devices,
                              [](DeviceContext&) { HIP_CHECK_EXC(hipDeviceSynchronize()); });
                m_startTime = clock::now();
            }
            else
            {
                // The span of a split run is host wall clock, so the devices must be idle when it
                // starts, as on the other path; otherwise earlier queued work would be counted.
                if(m_split != nullptr && m_split->numSlices() > 1)
                    forEachDevice(*m_devices,
                                  [](DeviceContext&) { HIP_CHECK_EXC(hipDeviceSynchronize()); });
                m_start.assign(m_devices->size(), nullptr);
                m_stop.assign(m_devices->size(), nullptr);
                for(size_t d = 0; d < m_devices->size(); d++)
                {
                    ScopedDevice device((*m_devices)[d]->deviceId);
                    HIP_CHECK_EXC(hipEventCreate(&m_start[d]));
                    HIP_CHECK_EXC(hipEventCreate(&m_stop[d]));
                    HIP_CHECK_EXC(hipEventRecord(m_start[d], (*m_devices)[d]->stream));
                }
                m_startTime = clock::now();
            }
        }

        void BenchmarkTimer::postEnqueues(TimingEvents const& startEvents,
                                          TimingEvents const& stopEvents)
        {
            if(!m_useGPUTimer)
            {
                forEachDevice(*m_devices,
                              [](DeviceContext&) { HIP_CHECK_EXC(hipDeviceSynchronize()); });
                m_endTime = clock::now();
            }
            else
            {
                // Surfaces kernel faults, which would otherwise yield bogus timings.
                for(size_t d = 0; d < m_devices->size(); d++)
                {
                    ScopedDevice device((*m_devices)[d]->deviceId);
                    HIP_CHECK_EXC(hipEventRecord(m_stop[d], (*m_devices)[d]->stream));
                }
                ScopedTimer timer("benchmark_event_sync");
                for(auto stop : m_stop)
                    HIP_CHECK_EXC(hipEventSynchronize(stop));
                m_endTime = clock::now();
            }
        }

        double BenchmarkTimer::takeBatchTimeMs()
        {
            // --split-devices: events of different devices cannot be compared, and the slowest
            // device's own time leaves out the skew between the devices' launches. Use the full
            // host-observed span, first launch to last device done, like the wall-clock timer.
            const bool splitRun = m_split != nullptr && m_split->numSlices() > 1;
            if(!m_useGPUTimer || splitRun)
            {
                if(m_useGPUTimer)
                    for(size_t d = 0; d < m_devices->size(); d++)
                    {
                        HIP_CHECK_EXC(hipEventDestroy(m_start[d]));
                        HIP_CHECK_EXC(hipEventDestroy(m_stop[d]));
                    }
                m_start.clear();
                m_stop.clear();
                return double_millis(m_endTime - m_startTime).count();
            }

            float maxMs = 0.0f;
            for(size_t d = 0; d < m_devices->size(); d++)
            {
                float eventMs = 0.0f;
                {
                    ScopedTimer timer("benchmark_event_elapsed_time");
                    HIP_CHECK_EXC(hipEventElapsedTime(&eventMs, m_start[d], m_stop[d]));
                }
                maxMs = std::max(maxMs, eventMs);
                {
                    ScopedTimer timer("benchmark_event_destroy");
                    HIP_CHECK_EXC(hipEventDestroy(m_start[d]));
                    HIP_CHECK_EXC(hipEventDestroy(m_stop[d]));
                }
            }
            m_start.clear();
            m_stop.clear();
            return maxMs;
        }

        void BenchmarkTimer::validateEnqueues(std::vector<size_t> const& slots,
                                              TimingEvents const&        startEvents,
                                              TimingEvents const&        stopEvents)
        {
            double_millis totalTime(takeBatchTimeMs());

            m_timeInSolution += totalTime;
            m_totalGPUTime += totalTime;
            m_numEnqueuesInSolution += startEvents.numInvocations();

            if(m_sleepPercent > 0)
            {
                auto sleepTime = totalTime * (m_sleepPercent / 100.0);

                // Deliberate idle time (--sleep-percent / SleepPercent), not work.
                ScopedTimer timer("benchmark_sleep");
                std::this_thread::sleep_for(sleepTime);
            }
        }

        void BenchmarkTimer::finalizeReport() {}

        int BenchmarkTimer::error() const
        {
            return 0;
        }
    } // namespace Client
} // namespace TensileLite
