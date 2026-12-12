// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for the client's timing and monitoring listeners: BenchmarkTimer (host-side
// bookkeeping and the real GPU/wall-clock timers), HardwareMonitor and
// HardwareMonitorListener (AMD-SMI sampling on a real device), and the DeviceContext
// helpers for fused all-to-all problems. Device-dependent tests skip without a device.

#include <gtest/gtest.h>

#include "BenchmarkTimer.hpp"
#include "ClientArgsTestUtils.hpp"
#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "HardwareMonitor.hpp"
#include "HardwareMonitorListener.hpp"
#include "ProgramOptions.hpp"
#include "ResultReporter.hpp"
#include "TimingEvents.hpp"

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2A.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    template <typename T>
    void setOption(po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    bool haveDevice()
    {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess && n > 0;
    }

    class TimerCapture : public ResultReporter
    {
    public:
        void reportValue_string(std::string const& key, std::string const& value) override
        {
            keys.push_back(key);
        }
        void reportValue_uint(std::string const& key, uint64_t value) override
        {
            set(key, static_cast<double>(value));
        }
        void reportValue_int(std::string const& key, int64_t value) override
        {
            set(key, static_cast<double>(value));
        }
        void reportValue_double(std::string const& key, double value) override
        {
            set(key, value);
        }
        void reportValue_sizes(std::string const& key, std::vector<size_t> const& value) override
        {
            keys.push_back(key);
        }
        void reportValue_vecOfSizes(std::string const&                      key,
                                    std::vector<std::vector<size_t>> const& value) override
        {
            keys.push_back(key);
        }
        void finalizeReport() override {}

        double at(std::string const& key) const
        {
            return values.at(key);
        }
        bool has(std::string const& key) const
        {
            return values.count(key) != 0;
        }

        std::map<std::string, double> values;
        std::vector<std::string>      keys;

    private:
        void set(std::string const& key, double v)
        {
            values[key] = v;
            keys.push_back(key);
        }
    };

    struct ReporterUnknownProblem : public ContractionProblem
    {
        ReporterUnknownProblem()
            : ContractionProblem(0)
        {
        }
        std::string description() const override
        {
            return "odd";
        }
        std::vector<ConstantDescriptor> const constants() const override
        {
            return {};
        }
    };

    po::variables_map timerArgs()
    {
        po::variables_map args;
        setOption(args, "num-warmups", 2);
        setOption(args, "sync-after-warmups", true);
        setOption(args, "num-benchmarks", 2);
        setOption(args, "num-enqueues-per-sync", 1);
        setOption(args, "max-enqueues-per-sync", -1);
        setOption(args, "min-flops-per-sync", size_t(0));
        setOption(args, "num-syncs-per-benchmark", 1);
        setOption(args, "use-gpu-timer", true);
        setOption(args, "sleep-percent", 0);
        setOption(args, "skip-slow-solution-ratio", 0.0f);
        setOption(args, "prob-sol-map", std::map<int, int>{});
        return args;
    }

    // Replaces the batch timing with scripted values, in microseconds.
    class ScriptedBatchTimer : public BenchmarkTimer
    {
    public:
        using BenchmarkTimer::BenchmarkTimer;
        std::vector<double> batchUs;

    protected:
        double takeBatchTimeMs() override
        {
            double us = batchUs.empty() ? 1.0 : batchUs.front();
            if(!batchUs.empty())
                batchUs.erase(batchUs.begin());
            return us / 1000.0;
        }
    };

    ContractionProblemGemm makeGemm(size_t n, double beta)
    {
        return ContractionProblemGemm::GEMM(false, false, n, n, n, n, n, n, beta, false, 1);
    }

    class ScriptedBenchmarkTimerTest : public ::testing::Test
    {
    protected:
        ScriptedBenchmarkTimerTest()
            : device(AMDGPU::Processor::gfx950, 256, "test-gfx950")
            , reporter(std::make_shared<TimerCapture>())
        {
            solution.sizeMapping.macroTile     = TensileLite::dim3(128, 128, 1);
            solution.sizeMapping.workGroupSize = TensileLite::dim3(256, 1, 1);
            solution.sizeMapping.threadTile    = TensileLite::dim3(1, 1, 1);
            solution.sizeMapping.depthU        = 64;
            solution.sizeMapping.globalSplitU  = 1;
        }

        // One batch of one launch, timed by the scripted timer.
        void batch(BenchmarkTimer& timer)
        {
            TimingEvents events({}, 1, 0);
            timer.preEnqueues();
            timer.postEnqueues(events, events);
            timer.validateEnqueues({0}, events, events);
        }

        void solve(ScriptedBatchTimer& timer, double us)
        {
            timer.preSolution(&solution);
            timer.batchUs.push_back(us);
            batch(timer);
            timer.postSolution();
        }

        AMDGPU                            device;
        ContractionSolution               solution;
        std::shared_ptr<TimerCapture> reporter;
    };
}

// ===========================================================================
// BenchmarkTimer: host-side bookkeeping (scripted batch times)
// ===========================================================================

TEST_F(ScriptedBenchmarkTimerTest, BenchmarkRunsAndWarmupCounts)
{
    ScriptedBatchTimer timer(timerArgs(), device, 0.0f);
    EXPECT_TRUE(timer.needMoreBenchmarkRuns());
    timer.preBenchmarkRun();
    timer.postBenchmarkRun();
    EXPECT_TRUE(timer.needMoreBenchmarkRuns());
    timer.preBenchmarkRun();
    timer.postBenchmarkRun();
    EXPECT_FALSE(timer.needMoreBenchmarkRuns());

    EXPECT_EQ(timer.numWarmupRuns(), 2u);
    EXPECT_NO_THROW(timer.setNumWarmupRuns(3));
    EXPECT_THROW(timer.setNumWarmupRuns(1), std::runtime_error);

    EXPECT_EQ(timer.numSyncs(), 1u);
    timer.setNumSyncs(4);
    timer.preSyncs();
    timer.postSyncs();
    timer.finalizeReport();
    EXPECT_EQ(timer.error(), 0);
}

TEST_F(ScriptedBenchmarkTimerTest, BandwidthCountsOptionalTensors)
{
    auto bandwidthOf = [&](ContractionProblemGemm& problem) {
        ScriptedBatchTimer timer(timerArgs(), device, 0.0f);
        timer.setReporter(reporter);
        timer.preProblem(&problem);
        solve(timer, 100.0);
        return reporter->at(ResultKey::GbpsBW);
    };

    auto   plain     = makeGemm(256, 0.0);
    double plainBw   = bandwidthOf(plain);
    auto   withC     = makeGemm(256, 1.0);
    double withCBw   = bandwidthOf(withC);
    const double cBw = 256.0 * 256 * 4 / 100.0 / 1e3;
    EXPECT_NEAR(withCBw - plainBw, cBw, 1e-6);

    auto withBias = makeGemm(256, 0.0);
    withBias.setUseBias(1);
    withBias.setBias(rocisa::DataType::Float, 256, 0);
    EXPECT_GT(bandwidthOf(withBias), plainBw);

    auto withE = makeGemm(256, 0.0);
    withE.setUseE(true);
    withE.setE(rocisa::DataType::Float, {256, 256, 1}, {1, 256, 256 * 256}, true);
    EXPECT_NEAR(bandwidthOf(withE) - plainBw, cBw, 1e-6);

    auto withScales = makeGemm(256, 0.0);
    withScales.setUseScaleAB("Scalar");
    withScales.setUseScaleCD(true);
    withScales.setUseScaleAlphaVec(1);
    EXPECT_GE(bandwidthOf(withScales), plainBw);
}

TEST_F(ScriptedBenchmarkTimerTest, ProblemSolutionMapRunsOnlyTheChosenSolution)
{
    auto args = timerArgs();
    // Problem 0 runs only its solution 1; problem 1 runs everything.
    setOption(args, "prob-sol-map", std::map<int, int>{{0, 1}});
    ScriptedBatchTimer timer(args, device, 0.0f);
    timer.setReporter(reporter);
    auto problem = makeGemm(256, 0.0);

    TimingEvents events({}, 1, 0);
    timer.preBenchmarkRun();
    timer.preProblem(&problem);

    timer.preSolution(&solution); // solution 0: skipped
    EXPECT_FALSE(timer.needMoreRunsInSolution());
    EXPECT_EQ(timer.numEnqueuesPerSync(), 0u);
    timer.preWarmup();
    timer.postWarmup(events, events);
    timer.postSolution();
    EXPECT_TRUE(std::isnan(reporter->at(ResultKey::TimeUS)));
    EXPECT_EQ(reporter->at(ResultKey::SpeedGFlops), 0.0);
    EXPECT_EQ(reporter->at(ResultKey::GbpsBW), 0.0);

    timer.preSolution(&solution); // solution 1: runs
    EXPECT_TRUE(timer.needMoreRunsInSolution());
    EXPECT_EQ(timer.numEnqueuesPerSync(), 1u);
    timer.preWarmup();
    timer.postWarmup(events, events); // no skip ratio: nothing to compare
    timer.batchUs = {20.0};
    batch(timer);
    timer.postSolution();
    EXPECT_NEAR(reporter->at(ResultKey::TimeUS), 20.0, 1e-9);

    testing::internal::CaptureStdout();
    timer.postProblem();
    testing::internal::GetCapturedStdout();

    timer.preProblem(&problem); // problem 1
    timer.preSolution(&solution);
    EXPECT_TRUE(timer.needMoreRunsInSolution());
    timer.postBenchmarkRun();
}

TEST_F(ScriptedBenchmarkTimerTest, RejectsUnknownProblemKind)
{
    // The projected performance is what needs the problem's concrete kind. With the extra
    // CSV columns it is reported in preSolution, so the unknown kind is rejected there.
    auto extraCols = timerArgs();
    setOption(extraCols, "csv-export-extra-cols", true);
    ScriptedBatchTimer timer(extraCols, device, 0.0f);
    timer.setReporter(reporter);
    ReporterUnknownProblem odd;
    timer.preProblem(&odd);
    EXPECT_THROW(timer.preSolution(&solution), std::runtime_error);

    // Without them it is computed only when a row asks for it, so preSolution accepts.
    ScriptedBatchTimer lazyTimer(timerArgs(), device, 0.0f);
    lazyTimer.setReporter(reporter);
    lazyTimer.preProblem(&odd);
    EXPECT_NO_THROW(lazyTimer.preSolution(&solution));

    auto args = timerArgs();
    setOption(args, "min-flops-per-sync", size_t(1));
    ScriptedBatchTimer flopsTimer(args, device, 0.0f);
    flopsTimer.preProblem(&odd);
    EXPECT_THROW(flopsTimer.numEnqueuesPerSync(), std::runtime_error);
}

// ===========================================================================
// BenchmarkTimer: real timers on a device
// ===========================================================================

namespace
{
    class DeviceBenchmarkTimerTest : public ScriptedBenchmarkTimerTest
    {
    protected:
        void SetUp() override
        {
            if(!haveDevice())
                GTEST_SKIP() << "needs a device";
            devices.push_back(std::make_shared<DeviceContext>(0, false));
        }

        // Records each invocation's start and stop event on the device stream, with
        // `work` enqueued between them.
        void record(TimingEvents const& start,
                    TimingEvents const& stop,
                    std::function<void(hipStream_t)> work)
        {
            auto stream = devices[0]->stream;
            for(size_t i = 0; i < start.numInvocations(); i++)
            {
                ASSERT_EQ(hipEventRecord(start.card(0)[i].front(), stream), hipSuccess);
                work(stream);
                ASSERT_EQ(hipEventRecord(stop.card(0)[i].back(), stream), hipSuccess);
            }
        }

        std::vector<std::shared_ptr<DeviceContext>> devices;
    };
}

TEST_F(DeviceBenchmarkTimerTest, GpuTimerMeasuresAnEmptyBatch)
{
    BenchmarkTimer timer(timerArgs(), device, 0.0f);
    timer.setReporter(reporter);
    timer.setDevices(&devices);
    auto problem = makeGemm(256, 0.0);
    timer.preProblem(&problem);
    timer.preSolution(&solution);
    TimingEvents events({}, 1, 0);
    timer.preEnqueues();
    timer.postEnqueues(events, events);
    timer.validateEnqueues({0}, events, events);
    timer.postSolution();
    double t = reporter->at(ResultKey::TimeUS);
    EXPECT_TRUE(std::isfinite(t));
    EXPECT_GE(t, 0.0);
}

TEST_F(DeviceBenchmarkTimerTest, SplitRunUsesHostSpanAcrossDevices)
{
    // Two slices, both placed on device 0.
    devices.push_back(std::make_shared<DeviceContext>(0, false));
    ClientProblemFactory factory(
        TensileLite::TestUtils::makeSplitClientArgs({256, 256, 1, 256}, 2, "M"));
    BenchmarkTimer timer(timerArgs(), device, 0.0f);
    timer.setSplit(&factory);
    timer.setReporter(reporter);
    timer.setDevices(&devices);
    timer.preProblem(factory.problems()[0].get());
    timer.preSolution(&solution);
    TimingEvents events({}, 1, 0);
    timer.preEnqueues();
    timer.postEnqueues(events, events);
    timer.validateEnqueues({0}, events, events);
    timer.postSolution();
    EXPECT_GE(reporter->at(ResultKey::TimeUS), 0.0);
}

TEST_F(DeviceBenchmarkTimerTest, SlowWarmupSkipsTheSolution)
{
    auto args = timerArgs();
    // Any solution whose warmups are not faster than the best so far is skipped.
    setOption(args, "skip-slow-solution-ratio", 1.0e9f);
    BenchmarkTimer timer(args, device, 0.0f);
    timer.setReporter(reporter);
    timer.setDevices(&devices);
    auto problem = makeGemm(256, 0.0);
    timer.preProblem(&problem);

    void*        buffer = nullptr;
    const size_t bytes  = size_t(512) << 20;
    ASSERT_EQ(hipMalloc(&buffer, bytes), hipSuccess);

    // First solution: empty warmups set the best time.
    {
        TimingEvents start(devices, 2, 1), stop(devices, 2, 1);
        record(start, stop, [](hipStream_t) {});
        timer.preSolution(&solution);
        timer.preWarmup();
        timer.postWarmup(start, stop);
        timer.validateWarmups({0, 0}, start, stop);
        EXPECT_TRUE(timer.needMoreRunsInSolution());
        EXPECT_EQ(timer.numEnqueuesPerSync(), 1u);
        timer.postSolution();
    }
    // Second solution: a large memset in its (single) warmup makes it slower.
    {
        TimingEvents start(devices, 1, 1), stop(devices, 1, 1);
        record(start, stop, [&](hipStream_t s) {
            ASSERT_EQ(hipMemsetAsync(buffer, 0, bytes, s), hipSuccess);
        });
        timer.preSolution(&solution);
        timer.postWarmup(start, stop);
        EXPECT_FALSE(timer.needMoreRunsInSolution());
        EXPECT_EQ(timer.numEnqueuesPerSync(), 0u);
        timer.postSolution();
        EXPECT_TRUE(std::isnan(reporter->at(ResultKey::TimeUS)));
    }
    EXPECT_EQ(hipFree(buffer), hipSuccess);

    testing::internal::CaptureStdout();
    timer.postProblem();
    auto out = testing::internal::GetCapturedStdout();
    EXPECT_NE(out.find("1 solutions were skipped"), std::string::npos) << out;
}

// ===========================================================================
// HardwareMonitor / HardwareMonitorListener
// ===========================================================================

namespace
{
    // AMD-SMI may not see the device (containers, permissions): skip then.
    std::unique_ptr<HardwareMonitor> makeMonitor(std::string& why)
    {
        if(!haveDevice())
        {
            why = "needs a device";
            return nullptr;
        }
        try
        {
            return std::make_unique<HardwareMonitor>(0);
        }
        catch(std::exception const& e)
        {
            why = std::string("AMD-SMI unavailable: ") + e.what();
            return nullptr;
        }
    }

    void expectNanOrPositive(double v)
    {
        EXPECT_TRUE(std::isnan(v) || v >= 0.0) << v;
    }
}

TEST(HardwareMonitorSampling, SamplesUntilStopped)
{
    std::string why;
    auto        monitor = makeMonitor(why);
    if(!monitor)
        GTEST_SKIP() << why;

    monitor->addTempMonitor(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT);
    monitor->addClockMonitor(AMDSMI_CLK_TYPE_SYS);
    monitor->addClockMonitor(AMDSMI_CLK_TYPE_SOC);
    monitor->addClockMonitor(AMDSMI_CLK_TYPE_MEM);
    monitor->addFanSpeedMonitor(0);
    EXPECT_EQ(monitor->getDeviceIndex(), 0);

    // Nothing collected yet.
    EXPECT_THROW(monitor->getAverageTemp(), std::runtime_error);
    EXPECT_THROW(monitor->getAverageClock(AMDSMI_CLK_TYPE_SYS), std::runtime_error);
    EXPECT_THROW(monitor->getAverageFanSpeed(0), std::runtime_error);
    // Not running.
    EXPECT_THROW(monitor->stop(), std::runtime_error);
    EXPECT_NO_THROW(monitor->wait());

    monitor->start();
    // Can't reconfigure or read while running.
    EXPECT_THROW(monitor->addClockMonitor(AMDSMI_CLK_TYPE_DCLK0), std::runtime_error);
    EXPECT_THROW(monitor->getAverageTemp(), std::runtime_error);
    EXPECT_THROW(monitor->start(), std::runtime_error);
    // No stop event and not stopped: waiting would never end.
    EXPECT_THROW(monitor->wait(), std::runtime_error);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    monitor->stop();
    monitor->wait();

    EXPECT_GT(monitor->getSamples(), 0u);
    expectNanOrPositive(monitor->getAverageTemp(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT));
    expectNanOrPositive(monitor->getAverageClock(AMDSMI_CLK_TYPE_SYS));
    expectNanOrPositive(monitor->getAverageClock(AMDSMI_CLK_TYPE_SOC));
    expectNanOrPositive(monitor->getAverageClock(AMDSMI_CLK_TYPE_MEM));
    expectNanOrPositive(monitor->getAverageFanSpeed(0));
    expectNanOrPositive(monitor->getMaxGfxFreqValues());

    // Only requested metrics can be read.
    EXPECT_THROW(monitor->getAverageClock(AMDSMI_CLK_TYPE_DCLK0), std::runtime_error);
    EXPECT_THROW(monitor->getAverageTemp(AMDSMI_TEMPERATURE_TYPE_JUNCTION, AMDSMI_TEMP_CURRENT),
                 std::runtime_error);
    EXPECT_THROW(monitor->getAverageFanSpeed(5), std::runtime_error);
}

TEST(HardwareMonitorSampling, RunsUntilAnEventCompletes)
{
    std::string why;
    auto        monitor = makeMonitor(why);
    if(!monitor)
        GTEST_SKIP() << why;
    monitor->addClockMonitor(AMDSMI_CLK_TYPE_MEM);

    hipEvent_t start = nullptr, stop = nullptr;
    ASSERT_EQ(hipEventCreate(&start), hipSuccess);
    ASSERT_EQ(hipEventCreate(&stop), hipSuccess);
    ASSERT_EQ(hipEventRecord(start, nullptr), hipSuccess);
    ASSERT_EQ(hipEventRecord(stop, nullptr), hipSuccess);
    ASSERT_EQ(hipEventSynchronize(stop), hipSuccess);

    // The stop event has completed, so one sample is taken.
    monitor->runUntilEvent(stop);
    monitor->wait();
    EXPECT_EQ(monitor->getSamples(), 1u);

    monitor->runBetweenEvents(start, stop);
    monitor->wait();
    EXPECT_EQ(monitor->getSamples(), 1u);
    expectNanOrPositive(monitor->getAverageClock(AMDSMI_CLK_TYPE_MEM));

    EXPECT_EQ(hipEventDestroy(start), hipSuccess);
    EXPECT_EQ(hipEventDestroy(stop), hipSuccess);
}

TEST(HardwareMonitorSampling, MinimumPeriodLimitsSampling)
{
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";
    std::unique_ptr<HardwareMonitor> monitor;
    try
    {
        monitor = std::make_unique<HardwareMonitor>(0, std::chrono::milliseconds(10));
    }
    catch(std::exception const& e)
    {
        GTEST_SKIP() << "AMD-SMI unavailable: " << e.what();
    }
    monitor->addTempMonitor();
    monitor->start();
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    monitor->stop();
    monitor->wait();
    // At most one sample per 10 ms, plus the first.
    EXPECT_GE(monitor->getSamples(), 1u);
    EXPECT_LE(monitor->getSamples(), 6u);
}

namespace
{
    po::variables_map monitorArgs(bool active, bool gpuTimer)
    {
        po::variables_map args;
        setOption(args, "hardware-monitor", active);
        setOption(args, "use-gpu-timer", gpuTimer);
        setOption(args, "device-idx", 0);
        return args;
    }

    std::unique_ptr<HardwareMonitorListener> makeListener(bool gpuTimer, std::string& why)
    {
        if(!haveDevice())
        {
            why = "needs a device";
            return nullptr;
        }
        try
        {
            return std::make_unique<HardwareMonitorListener>(monitorArgs(true, gpuTimer));
        }
        catch(std::exception const& e)
        {
            why = std::string("AMD-SMI unavailable: ") + e.what();
            return nullptr;
        }
    }

    void expectMonitorReport(TimerCapture const& r)
    {
        for(auto const& key : {ResultKey::DeviceIndex,
                               ResultKey::TempEdge,
                               ResultKey::ClockRateSys,
                               ResultKey::ClockRateSOC,
                               ResultKey::ClockRateMem,
                               ResultKey::FanSpeedRPMs,
                               ResultKey::HardwareSampleCount,
                               ResultKey::GfxFrequency})
            EXPECT_TRUE(r.has(key)) << key;
        EXPECT_EQ(r.at(ResultKey::DeviceIndex), 0.0);
        EXPECT_GE(r.at(ResultKey::HardwareSampleCount), 1.0);
    }
}

TEST(HardwareMonitorListenerModes, WallClockModeReportsSamples)
{
    std::string why;
    auto        l = makeListener(false, why);
    if(!l)
        GTEST_SKIP() << why;
    auto reporter = std::make_shared<TimerCapture>();
    l->setReporter(reporter);
    TimingEvents events({}, 1, 0);
    l->preEnqueues();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    l->postEnqueues(events, events);
    l->validateEnqueues({0}, events, events);
    expectMonitorReport(*reporter);
}

TEST(HardwareMonitorListenerModes, GpuTimerModeSamplesBetweenEvents)
{
    std::string why;
    auto        l = makeListener(true, why);
    if(!l)
        GTEST_SKIP() << why;
    auto reporter = std::make_shared<TimerCapture>();
    l->setReporter(reporter);

    std::vector<std::shared_ptr<DeviceContext>> devices{std::make_shared<DeviceContext>(0, false)};
    TimingEvents start(devices, 1, 1), stop(devices, 1, 1);
    ASSERT_EQ(hipEventRecord(start.card(0)[0][0], devices[0]->stream), hipSuccess);
    ASSERT_EQ(hipEventRecord(stop.card(0)[0][0], devices[0]->stream), hipSuccess);

    l->preEnqueues(); // monitoring is started by the events instead
    l->postEnqueues(start, stop);
    l->validateEnqueues({0}, start, stop);
    expectMonitorReport(*reporter);
}

// ===========================================================================
// DeviceContext and fused all-to-all helpers
// ===========================================================================

namespace
{
    // A fused GEMM problem: M x N x K with N tokens, world ranks.
    ContractionProblemGemm makeFused(FusedA2A mode, size_t world, size_t m, size_t n)
    {
        constexpr size_t K = 256;
        auto             p = ContractionProblemGemm::GEMM_Strides(true,
                                                      false,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      rocisa::DataType::BFloat16,
                                                      m,
                                                      n,
                                                      K,
                                                      1,
                                                      K,
                                                      K * m,
                                                      K,
                                                      K * n,
                                                      m,
                                                      m * n,
                                                      m,
                                                      m * n,
                                                      0.0);
        p.setFusedA2A(mode);
        p.setWorld(static_cast<uint32_t>(world));
        p.setFusedA2AExtent(static_cast<int64_t>(m));
        p.setA2ABuf();
        return p;
    }

    void fillFusedSolution(ContractionSolution& s)
    {
        s.sizeMapping.macroTile     = TensileLite::dim3(128, 128, 1);
        s.sizeMapping.workGroupSize = TensileLite::dim3(256, 1, 1);
        s.sizeMapping.threadTile    = TensileLite::dim3(1, 1, 1);
        s.sizeMapping.depthU        = 64;
        s.sizeMapping.globalSplitU  = 1;
    }

    // True when DeviceContext refuses SDMA peers because the client was built without
    // TENSILELITE_ENABLE_SDMA (no device calls happen on that path).
    bool sdmaDisabled()
    {
        try
        {
            DeviceContext ctx(0, true, 0, {0});
        }
        catch(std::runtime_error const& e)
        {
            return std::string(e.what()).find("TENSILELITE_ENABLE_SDMA") != std::string::npos;
        }
        catch(...)
        {
        }
        return false;
    }
}

TEST(DeviceContextFusedState, CheckFusedSolutionNeedsALargeEnoughSynchronizer)
{
    AMDGPU hw(AMDGPU::Processor::gfx950, 256, "test-gfx950");
    ContractionSolution solution;
    fillFusedSolution(solution);

    auto gemmA2A = makeFused(FusedA2A::GemmA2A, 4, 1024, 512);
    try
    {
        checkFusedA2ASolution(gemmA2A, solution, hw, 4);
        ADD_FAILURE() << "expected the empty Synchronizer to be rejected";
    }
    catch(std::runtime_error const& e)
    {
        EXPECT_NE(std::string(e.what()).find("the counter needs"), std::string::npos) << e.what();
    }
    gemmA2A.setSynchronizer(rocisa::DataType::Int32, 1 << 16);
    EXPECT_NO_THROW(checkFusedA2ASolution(gemmA2A, solution, hw, 4));

    auto a2aGemm = makeFused(FusedA2A::A2AGemm, 4, 1024, 512);
    EXPECT_THROW(checkFusedA2ASolution(a2aGemm, solution, hw, 4), std::runtime_error);
    a2aGemm.setSynchronizer(rocisa::DataType::Int32, 1 << 16);
    EXPECT_NO_THROW(checkFusedA2ASolution(a2aGemm, solution, hw, 4));

    // A2AGemm sizes its counter from the CU count.
    AMDGPU noCus(AMDGPU::Processor::gfx950, 0, "test-gfx950");
    try
    {
        checkFusedA2ASolution(a2aGemm, solution, noCus, 4);
        ADD_FAILURE() << "expected a missing CU count to be rejected";
    }
    catch(std::runtime_error const& e)
    {
        EXPECT_NE(std::string(e.what()).find("no CU count"), std::string::npos) << e.what();
    }
}

TEST(DeviceContextFusedState, RankInputsOfFusedProblemsFillTheRank)
{
    if(!sdmaDisabled())
        GTEST_SKIP() << "with SDMA the peers need real queues";
    std::vector<std::shared_ptr<DeviceContext>> devices{std::make_shared<DeviceContext>(0, true),
                                                        std::make_shared<DeviceContext>(0, true)};
    int sync0 = 0, sync1 = 0;
    for(auto* sync : {&sync0, &sync1})
    {
        auto in          = std::make_shared<ContractionInputs>();
        in->Synchronizer = sync;
        devices[sync == &sync0 ? 0 : 1]->inputArr.push_back(in);
    }
    auto              fused = makeFused(FusedA2A::GemmA2A, 2, 256, 128);
    ContractionInputs scratch;
    auto const*       out = rankInputs(scratch, fused, devices, 1, 5);
    ASSERT_EQ(out, &scratch);
    EXPECT_EQ(scratch.Synchronizer, &sync1);
    EXPECT_EQ(scratch.fusedA2ACounter, &sync1);
    EXPECT_EQ(scratch.fusedA2AMyRank, 1u);
    EXPECT_EQ(scratch.fusedA2ADrain, uint32_t(FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND));
}

TEST(DeviceContextFusedState, ResetCommBuffersClearsFlagsAndPoisonsGatherBuffers)
{
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";

    for(FusedA2A mode : {FusedA2A::GemmA2A, FusedA2A::A2AGemm})
    {
        auto fused = makeFused(mode, 2, 256, 128);
        fused.setSynchronizer(rocisa::DataType::Int32, 1024);
        const size_t bufBytes
            = fused.tensors()[ContractionProblemGemm::TENSOR::A2A_BUF].totalAllocatedBytes();
        const size_t syncBytes
            = fused.tensors()[ContractionProblemGemm::TENSOR::Synchronizer].totalAllocatedBytes();
        ASSERT_GT(bufBytes, 0u);
        ASSERT_GT(syncBytes, 0u);

        std::vector<std::shared_ptr<DeviceContext>> devices{
            std::make_shared<DeviceContext>(0, false, kCommFlagsBytes)};
        void* a2aBuf = nullptr;
        void* sync   = nullptr;
        ASSERT_EQ(hipMalloc(&a2aBuf, bufBytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&sync, syncBytes), hipSuccess);
        ASSERT_EQ(hipMemset(a2aBuf, 0x5A, bufBytes), hipSuccess);
        ASSERT_EQ(hipMemset(sync, 0x5A, syncBytes), hipSuccess);
        ASSERT_EQ(hipMemset(devices[0]->commFlags, 0x5A, kCommFlagsBytes), hipSuccess);
        auto in          = std::make_shared<ContractionInputs>();
        in->a2aBuf       = a2aBuf;
        in->Synchronizer = sync;
        devices[0]->inputArr.push_back(in);

        resetCommBuffers(fused, devices);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        auto expectAll = [](void* dev, size_t bytes, uint8_t value) {
            std::vector<uint8_t> host(bytes);
            ASSERT_EQ(hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(std::count(host.begin(), host.end(), value), static_cast<long>(bytes));
        };
        expectAll(devices[0]->commFlags, kCommFlagsBytes, 0);
        expectAll(sync, syncBytes, 0);
        expectAll(a2aBuf, bufBytes, mode == FusedA2A::GemmA2A ? 0 : 0xC7);

        EXPECT_EQ(hipFree(a2aBuf), hipSuccess);
        EXPECT_EQ(hipFree(sync), hipSuccess);
    }

    // Unfused problems leave the buffers alone (and need no devices).
    auto plain
        = ContractionProblemGemm::GEMM(false, false, 64, 64, 64, 64, 64, 64, 0.0, false, 1);
    EXPECT_NO_THROW(resetCommBuffers(plain, {}));
}
