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
        void setRowValueProvider(RowValueProvider const& provider) override
        {
            rowProvider = provider;
        }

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
        RowValueProvider              rowProvider;

    private:
        void set(std::string const& key, double v)
        {
            values[key] = v;
            keys.push_back(key);
        }
    };

    // Runs f and expects a std::runtime_error whose message contains `part`.
    template <typename F>
    void expectThrowsWith(F&& f, std::string const& part)
    {
        try
        {
            f();
            ADD_FAILURE() << "expected a std::runtime_error containing '" << part << "'";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find(part), std::string::npos)
                << "expected '" << part << "' in: " << e.what();
        }
    }

    // Device memory that is freed even when an ASSERT leaves the test early.
    struct DeviceBuffer
    {
        explicit DeviceBuffer(size_t bytes)
        {
            status = hipMalloc(&ptr, bytes);
        }
        ~DeviceBuffer()
        {
            if(ptr != nullptr)
                static_cast<void>(hipFree(ptr));
        }
        DeviceBuffer(DeviceBuffer const&)            = delete;
        DeviceBuffer& operator=(DeviceBuffer const&) = delete;

        // Frees now and returns the status, for tests that assert on it.
        hipError_t release()
        {
            hipError_t e = hipFree(ptr);
            ptr          = nullptr;
            return e;
        }

        void*      ptr    = nullptr;
        hipError_t status = hipSuccess;
    };

    // An event that is destroyed even when an ASSERT leaves the test early.
    struct ScopedEvent
    {
        ScopedEvent()
        {
            status = hipEventCreate(&event);
        }
        ~ScopedEvent()
        {
            if(event != nullptr)
                static_cast<void>(hipEventDestroy(event));
        }
        ScopedEvent(ScopedEvent const&)            = delete;
        ScopedEvent& operator=(ScopedEvent const&) = delete;

        hipError_t release()
        {
            hipError_t e = hipEventDestroy(event);
            event        = nullptr;
            return e;
        }

        hipEvent_t event  = nullptr;
        hipError_t status = hipSuccess;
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
    // Exactly the requested number of warmups is enough; one fewer is not.
    EXPECT_NO_THROW(timer.setNumWarmupRuns(2));
    expectThrowsWith([&]() { timer.setNumWarmupRuns(1); }, " warmup runs, got 1.");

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
        timer.preBenchmarkRun();
        timer.preProblem(&problem);
        solve(timer, 100.0);
        return reporter->at(ResultKey::GbpsBW);
    };
    // Bytes moved in one 100 us launch, as GB/s: bytes / us is MB/s, / 1e3 is GB/s.
    auto gbps = [](double bytes) { return bytes / 100.0 / 1e3; };

    // 256 x 256 x 256 float GEMM, one batch: A and B are read and D is written, each
    // 256 * 256 * 4 bytes. 3 * 262144 B / 100 us / 1e3 = 7.86432 GB/s.
    const double matrixBytes = 256.0 * 256 * 4;
    auto         plain       = makeGemm(256, 0.0);
    const double plainBw     = bandwidthOf(plain);
    EXPECT_NEAR(plainBw, 7.86432, 1e-9);
    EXPECT_NEAR(plainBw, gbps(3 * matrixBytes), 1e-9);

    // beta != 0 also reads C.
    auto         withC   = makeGemm(256, 1.0);
    const double withCBw = bandwidthOf(withC);
    const double cBw     = gbps(matrixBytes);
    EXPECT_NEAR(withCBw - plainBw, cBw, 1e-6);
    EXPECT_NEAR(withCBw, gbps(4 * matrixBytes), 1e-9);

    // A float bias of 256 elements, one per batch: sizes {256, 1, 1} with strides {1, 256, 0}
    // allocate 1 + 255 * 1 + 0 * 256 + 0 * 0 = 256 elements, 1024 bytes.
    auto withBias = makeGemm(256, 0.0);
    withBias.setUseBias(1);
    withBias.setBias(rocisa::DataType::Float, 256, 0);
    ASSERT_EQ(withBias.bias().totalAllocatedBytes(), 1024u);
    const double withBiasBw = bandwidthOf(withBias);
    EXPECT_GT(withBiasBw, plainBw);
    EXPECT_NEAR(withBiasBw, gbps(3 * matrixBytes + 1024), 1e-9);

    auto withE = makeGemm(256, 0.0);
    withE.setUseE(true);
    withE.setE(rocisa::DataType::Float, {256, 256, 1}, {1, 256, 256 * 256}, true);
    const double withEBw = bandwidthOf(withE);
    EXPECT_NEAR(withEBw - plainBw, cBw, 1e-6);
    EXPECT_NEAR(withEBw, gbps(4 * matrixBytes), 1e-9);

    // The scale flags alone describe no tensors, so they add no bytes.
    auto withScaleFlags = makeGemm(256, 0.0);
    withScaleFlags.setUseScaleAB("Scalar");
    withScaleFlags.setUseScaleCD(true);
    withScaleFlags.setUseScaleAlphaVec(1);
    const double withScaleFlagsBw = bandwidthOf(withScaleFlags);
    EXPECT_GE(withScaleFlagsBw, plainBw);
    EXPECT_DOUBLE_EQ(withScaleFlagsBw, plainBw);

    // With the scale tensors: scaleA, scaleB and scaleAlphaVec of 256 floats (1024 bytes each),
    // scaleC and scaleD of one float (4 bytes each): 3 * 1024 + 2 * 4 = 3080 bytes more.
    auto withScales = makeGemm(256, 0.0);
    withScales.setUseScaleAB("Scalar");
    withScales.setUseScaleCD(true);
    withScales.setUseScaleAlphaVec(1);
    withScales.setScaleA(rocisa::DataType::Float, 256);
    withScales.setScaleB(rocisa::DataType::Float, 256);
    withScales.setScaleC(rocisa::DataType::Float);
    withScales.setScaleD(rocisa::DataType::Float);
    withScales.setScaleAlphaVec(rocisa::DataType::Float, 256);
    const double withScalesBw = bandwidthOf(withScales);
    EXPECT_GE(withScalesBw, plainBw);
    EXPECT_NEAR(withScalesBw, gbps(3 * matrixBytes + 3080), 1e-9);

    // Each scale group is counted on its own flag.
    auto withScaleAB = makeGemm(256, 0.0);
    withScaleAB.setUseScaleAB("Scalar");
    withScaleAB.setScaleA(rocisa::DataType::Float, 256);
    withScaleAB.setScaleB(rocisa::DataType::Float, 256);
    EXPECT_NEAR(bandwidthOf(withScaleAB), gbps(3 * matrixBytes + 2048), 1e-9);

    auto withScaleCD = makeGemm(256, 0.0);
    withScaleCD.setUseScaleCD(true);
    withScaleCD.setScaleC(rocisa::DataType::Float);
    withScaleCD.setScaleD(rocisa::DataType::Float);
    EXPECT_NEAR(bandwidthOf(withScaleCD), gbps(3 * matrixBytes + 8), 1e-9);

    auto withAlphaVec = makeGemm(256, 0.0);
    withAlphaVec.setUseScaleAlphaVec(1);
    withAlphaVec.setScaleAlphaVec(rocisa::DataType::Float, 256);
    EXPECT_NEAR(bandwidthOf(withAlphaVec), gbps(3 * matrixBytes + 1024), 1e-9);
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
    // One sync of one enqueue was asked for, and it has run.
    EXPECT_FALSE(timer.needMoreRunsInSolution());
    timer.postSolution();
    EXPECT_NEAR(reporter->at(ResultKey::TimeUS), 20.0, 1e-9);
    // 2 * 256^3 = 33554432 flops in 20 us: 33554432 / 20 / 1000 = 1677.7216 GFlops.
    EXPECT_NEAR(reporter->at(ResultKey::SpeedGFlops), 1677.7216, 1e-6);
    // A and B read, D written: 3 * 256 * 256 * 4 = 786432 bytes in 20 us = 39.3216 GB/s.
    EXPECT_NEAR(reporter->at(ResultKey::GbpsBW), 39.3216, 1e-9);

    testing::internal::CaptureStdout();
    timer.postProblem();
    testing::internal::GetCapturedStdout();

    timer.preProblem(&problem); // problem 1: not in the map, so every solution runs
    for(int sol = 0; sol < 3; sol++)
    {
        timer.preSolution(&solution);
        EXPECT_TRUE(timer.needMoreRunsInSolution()) << "solution " << sol;
        EXPECT_EQ(timer.numEnqueuesPerSync(), 1u) << "solution " << sol;
        timer.batchUs = {10.0 * (sol + 1)};
        batch(timer);
        EXPECT_FALSE(timer.needMoreRunsInSolution()) << "solution " << sol;
        timer.postSolution();
        EXPECT_NEAR(reporter->at(ResultKey::TimeUS), 10.0 * (sol + 1), 1e-9) << "solution " << sol;
    }
    timer.postBenchmarkRun();
}

TEST_F(ScriptedBenchmarkTimerTest, RejectsUnknownProblemKind)
{
    const std::string castError = "Failed to cast problem to any ContractionProblem";

    // The projected performance is what needs the problem's concrete kind. With the extra
    // CSV columns it is reported in preSolution, so the unknown kind is rejected there.
    auto extraCols = timerArgs();
    setOption(extraCols, "csv-export-extra-cols", true);
    ScriptedBatchTimer timer(extraCols, device, 0.0f);
    timer.setReporter(reporter);
    ReporterUnknownProblem odd;
    timer.preBenchmarkRun();
    timer.preProblem(&odd);
    expectThrowsWith([&]() { timer.preSolution(&solution); }, castError);
    EXPECT_FALSE(reporter->has(ResultKey::TotalGranularity));
    EXPECT_FALSE(static_cast<bool>(reporter->rowProvider));

    // Without them it is computed only when a row asks for it, so preSolution accepts.
    ScriptedBatchTimer lazyTimer(timerArgs(), device, 0.0f);
    lazyTimer.setReporter(reporter);
    lazyTimer.preBenchmarkRun();
    lazyTimer.preProblem(&odd);
    EXPECT_NO_THROW(lazyTimer.preSolution(&solution));
    EXPECT_FALSE(reporter->has(ResultKey::TotalGranularity));
    // The row's values are left to a provider, which is where the unknown kind is rejected.
    ASSERT_TRUE(static_cast<bool>(reporter->rowProvider));
    expectThrowsWith([&]() { reporter->rowProvider(*reporter); }, castError);
    EXPECT_FALSE(reporter->has(ResultKey::TotalGranularity));
    // The solution's results need the flop count, so they reject the unknown kind as well.
    expectThrowsWith([&]() { lazyTimer.postSolution(); }, castError);
    EXPECT_FALSE(reporter->has(ResultKey::TimeUS));

    auto args = timerArgs();
    setOption(args, "min-flops-per-sync", size_t(1));
    ScriptedBatchTimer flopsTimer(args, device, 0.0f);
    flopsTimer.preBenchmarkRun();
    flopsTimer.preProblem(&odd);
    expectThrowsWith([&]() { flopsTimer.numEnqueuesPerSync(); }, castError);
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

TEST_F(DeviceBenchmarkTimerTest, SlowWarmupSkipsTheSolution)
{
    auto args = timerArgs();
    // With this ratio any solution whose warmups are not faster than the best so far is
    // skipped.
    setOption(args, "skip-slow-solution-ratio", 1.0e9f);
    BenchmarkTimer timer(args, device, 0.0f);
    timer.setReporter(reporter);
    timer.setDevices(&devices);
    auto problem = makeGemm(256, 0.0);
    timer.preBenchmarkRun();
    timer.preProblem(&problem);

    const size_t bytes = size_t(64) << 20;
    DeviceBuffer buffer(bytes);
    ASSERT_EQ(buffer.status, hipSuccess);

    // Both solutions are given the same recorded warmups, so the comparison does not
    // depend on how busy the device is: the first sets the best time, and the second,
    // being no faster, is skipped. The memset keeps the measured time above zero.
    TimingEvents start(devices, 2, 1), stop(devices, 2, 1);
    record(start, stop, [&](hipStream_t s) {
        ASSERT_EQ(hipMemsetAsync(buffer.ptr, 0, bytes, s), hipSuccess);
    });
    {
        timer.preSolution(&solution);
        timer.preWarmup();
        timer.postWarmup(start, stop);
        timer.validateWarmups({0, 0}, start, stop);
        EXPECT_TRUE(timer.needMoreRunsInSolution());
        EXPECT_EQ(timer.numEnqueuesPerSync(), 1u);
        timer.postSolution();
    }
    {
        timer.preSolution(&solution);
        timer.postWarmup(start, stop);
        EXPECT_FALSE(timer.needMoreRunsInSolution());
        EXPECT_EQ(timer.numEnqueuesPerSync(), 0u);
        timer.postSolution();
        EXPECT_TRUE(std::isnan(reporter->at(ResultKey::TimeUS)));
    }
    EXPECT_EQ(buffer.release(), hipSuccess);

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

    // Limits no device reaches, whatever the machine. They catch a value reported in the
    // wrong unit (Hz for MHz, millidegrees for degrees), not a wrong value in the right unit.
    constexpr double kMaxPlausibleTempC    = 200.0;
    constexpr double kMaxPlausibleClockMHz = 1.0e5;
    constexpr double kMaxPlausibleFanRpm   = 1.0e5;

    // NaN (the metric could not be read) or a value within [0, max].
    void expectNanOrWithin(double v, double max, std::string const& what)
    {
        expectNanOrPositive(v);
        EXPECT_TRUE(std::isnan(v) || v <= max) << what << ": " << v << " exceeds " << max;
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
    const std::string noData = "No data points collected!";
    expectThrowsWith([&]() { monitor->getAverageTemp(); }, noData);
    expectThrowsWith([&]() { monitor->getAverageClock(AMDSMI_CLK_TYPE_SYS); }, noData);
    expectThrowsWith([&]() { monitor->getAverageFanSpeed(0); }, noData);
    EXPECT_EQ(monitor->getSamples(), 0u);
    // Not running.
    expectThrowsWith([&]() { monitor->stop(); }, "Monitor is not active.");
    EXPECT_NO_THROW(monitor->wait());

    monitor->start();
    // Can't reconfigure or read while running.
    const std::string active = "Monitor is active.";
    expectThrowsWith([&]() { monitor->addClockMonitor(AMDSMI_CLK_TYPE_DCLK0); }, active);
    expectThrowsWith([&]() { monitor->getAverageTemp(); }, active);
    expectThrowsWith([&]() { monitor->start(); }, active);
    // No stop event and not stopped: waiting would never end.
    expectThrowsWith([&]() { monitor->wait(); }, "no end condition");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    monitor->stop();
    monitor->wait();

    EXPECT_GT(monitor->getSamples(), 0u);
    expectNanOrWithin(monitor->getAverageTemp(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT),
                      kMaxPlausibleTempC,
                      "edge temperature");
    expectNanOrWithin(
        monitor->getAverageClock(AMDSMI_CLK_TYPE_SYS), kMaxPlausibleClockMHz, "sys clock");
    expectNanOrWithin(
        monitor->getAverageClock(AMDSMI_CLK_TYPE_SOC), kMaxPlausibleClockMHz, "soc clock");
    expectNanOrWithin(
        monitor->getAverageClock(AMDSMI_CLK_TYPE_MEM), kMaxPlausibleClockMHz, "mem clock");
    expectNanOrWithin(monitor->getAverageFanSpeed(0), kMaxPlausibleFanRpm, "fan speed");
    expectNanOrWithin(monitor->getMaxGfxFreqValues(), kMaxPlausibleClockMHz, "max gfx frequency");
    // The default arguments read the edge temperature and fan 0.
    const double edgeTemp
        = monitor->getAverageTemp(AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT);
    if(!std::isnan(edgeTemp))
        EXPECT_EQ(monitor->getAverageTemp(), edgeTemp);
    const double fan0 = monitor->getAverageFanSpeed(0);
    if(!std::isnan(fan0))
        EXPECT_EQ(monitor->getAverageFanSpeed(), fan0);

    // Only requested metrics can be read.
    const std::string notRequested = "that wasn't requested";
    expectThrowsWith([&]() { monitor->getAverageClock(AMDSMI_CLK_TYPE_DCLK0); }, notRequested);
    expectThrowsWith(
        [&]() {
            monitor->getAverageTemp(AMDSMI_TEMPERATURE_TYPE_JUNCTION, AMDSMI_TEMP_CURRENT);
        },
        notRequested);
    expectThrowsWith([&]() { monitor->getAverageFanSpeed(5); }, notRequested);
}

TEST(HardwareMonitorSampling, RunsUntilAnEventCompletes)
{
    std::string why;
    auto        monitor = makeMonitor(why);
    if(!monitor)
        GTEST_SKIP() << why;
    monitor->addClockMonitor(AMDSMI_CLK_TYPE_MEM);

    ScopedEvent start, stop;
    ASSERT_EQ(start.status, hipSuccess);
    ASSERT_EQ(stop.status, hipSuccess);
    ASSERT_EQ(hipEventRecord(start.event, nullptr), hipSuccess);
    ASSERT_EQ(hipEventRecord(stop.event, nullptr), hipSuccess);
    ASSERT_EQ(hipEventSynchronize(stop.event), hipSuccess);

    // The stop event has completed, so one sample is taken.
    monitor->runUntilEvent(stop.event);
    monitor->wait();
    EXPECT_EQ(monitor->getSamples(), 1u);

    monitor->runBetweenEvents(start.event, stop.event);
    monitor->wait();
    EXPECT_EQ(monitor->getSamples(), 1u);
    expectNanOrWithin(
        monitor->getAverageClock(AMDSMI_CLK_TYPE_MEM), kMaxPlausibleClockMHz, "mem clock");

    EXPECT_EQ(start.release(), hipSuccess);
    EXPECT_EQ(stop.release(), hipSuccess);
}

TEST(HardwareMonitorSampling, MinimumPeriodLimitsSampling)
{
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";
    const auto                       period = std::chrono::milliseconds(25);
    std::unique_ptr<HardwareMonitor> monitor;
    try
    {
        monitor = std::make_unique<HardwareMonitor>(0, period);
    }
    catch(std::exception const& e)
    {
        GTEST_SKIP() << "AMD-SMI unavailable: " << e.what();
    }
    monitor->addTempMonitor();

    // Every sample is taken between these two stamps, on the monitor's own (steady) clock.
    const auto begin = HardwareMonitor::clock::now();
    monitor->start();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    monitor->stop();
    monitor->wait();
    const auto elapsed = HardwareMonitor::clock::now() - begin;

    // The monitor samples, then waits for the next collection time, which is one period after
    // the previous wait ended. The first wait has no previous one, so it does not sleep: samples
    // 1 and 2 are back to back. From then on each wait ends at least one period after the wait
    // before it, so sample n (n >= 3) is taken at least (n - 2) periods after the first wait,
    // which is itself after `begin`. All n samples lie within `elapsed`, hence
    //     n <= elapsed / period + 2.
    // The bound follows the measured time, so a sleep that overshoots only raises it.
    const size_t maxSamples = static_cast<size_t>(elapsed / period) + 2;
    EXPECT_LE(monitor->getSamples(), maxSamples)
        << "in " << std::chrono::duration<double, std::milli>(elapsed).count() << " ms";
    // No more than one sample is guaranteed: a sample has no time limit (the first one may
    // retry the frequency query for up to a second), so stop() may already be set when the
    // first sample ends.
    EXPECT_GE(monitor->getSamples(), 1u);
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
        // Each key is reported once per batch.
        for(auto const& key : {ResultKey::DeviceIndex,
                               ResultKey::TempEdge,
                               ResultKey::ClockRateSys,
                               ResultKey::ClockRateSOC,
                               ResultKey::ClockRateMem,
                               ResultKey::FanSpeedRPMs,
                               ResultKey::HardwareSampleCount,
                               ResultKey::GfxFrequency})
            EXPECT_EQ(std::count(r.keys.begin(), r.keys.end(), key), 1) << key;
        EXPECT_EQ(r.keys.size(), 8u);
        if(r.has(ResultKey::TempEdge))
            expectNanOrWithin(r.at(ResultKey::TempEdge), kMaxPlausibleTempC, ResultKey::TempEdge);
        for(auto const& key :
            {ResultKey::ClockRateSys, ResultKey::ClockRateSOC, ResultKey::ClockRateMem})
            if(r.has(key))
                expectNanOrWithin(r.at(key), kMaxPlausibleClockMHz, key);
        if(r.has(ResultKey::FanSpeedRPMs))
            expectNanOrWithin(
                r.at(ResultKey::FanSpeedRPMs), kMaxPlausibleFanRpm, ResultKey::FanSpeedRPMs);
        if(r.has(ResultKey::GfxFrequency))
            expectNanOrWithin(
                r.at(ResultKey::GfxFrequency), kMaxPlausibleClockMHz, ResultKey::GfxFrequency);
    }
}

// An inactive listener creates no monitor, so it needs neither a device nor AMD-SMI.
TEST(HardwareMonitorListenerModes, InactiveListenerReportsNothing)
{
    for(bool gpuTimer : {false, true})
    {
        HardwareMonitorListener l(monitorArgs(false, gpuTimer));
        auto                    reporter = std::make_shared<TimerCapture>();
        l.setReporter(reporter);
        // No device and no kernel: an active listener would read the first and last event.
        TimingEvents events({}, 1, 0);
        EXPECT_NO_THROW(l.preEnqueues());
        EXPECT_NO_THROW(l.postEnqueues(events, events));
        EXPECT_NO_THROW(l.validateEnqueues({0}, events, events));
        EXPECT_TRUE(reporter->keys.empty()) << "gpu timer: " << gpuTimer;
        EXPECT_TRUE(reporter->values.empty()) << "gpu timer: " << gpuTimer;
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

    // The smallest Synchronizer that is accepted, and the largest that is rejected, in Int32
    // elements of 4 bytes. Both problems are M = 1024, N = 512 on 4 ranks, with 128 x 128
    // macro tiles and 256 CUs.
    auto checkWith = [&](FusedA2A mode, size_t elements) {
        auto problem = makeFused(mode, 4, 1024, 512);
        problem.setSynchronizer(rocisa::DataType::Int32, elements);
        checkFusedA2ASolution(problem, solution, hw, 4);
    };
    // GemmA2A: the cursors take 8 ranks * 2 * 8 bytes = 128, counter2 (8 * 4 bytes) starts at
    // 128, counter3 at the next 64-byte line, 192, and counter1 at the line after it, 256.
    // counter1 holds world * tokenTiles = 4 * ceil(512 / 128) = 16 words: 256 + 64 = 320 bytes,
    // 80 elements.
    expectThrowsWith([&]() { checkWith(FusedA2A::GemmA2A, 79); },
                     "the counter needs 320 bytes; the Synchronizer holds 316.");
    EXPECT_NO_THROW(checkWith(FusedA2A::GemmA2A, 80));
    // A2AGemm: tokenBlocks = ceil(512 / 128) = 4 and featureBlocks = ceil(1024 / 128) = 8.
    // After the 128 bytes of cursors: the flags, tokenBlocks * (world - 1) * subRounds(1) = 12
    // words, rounded up to a line, 64; the tallies, tokenBlocks + 1 = 5 words, also 64; and one
    // word per batch, (4 - 1) * 8 / 256 + 1 = 1 batch, 4. 128 + 64 + 64 + 4 = 260 bytes, 65
    // elements.
    ASSERT_EQ(solution.sizeMapping.a2aSubRounds, 1);
    expectThrowsWith([&]() { checkWith(FusedA2A::A2AGemm, 64); },
                     "the counter needs 260 bytes; the Synchronizer holds 256.");
    EXPECT_NO_THROW(checkWith(FusedA2A::A2AGemm, 65));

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
    // Two rotating buffers per device, told apart by their Synchronizer: sync[rank][slot].
    int sync[2][2] = {};
    for(size_t rank = 0; rank < 2; rank++)
        for(size_t slot = 0; slot < 2; slot++)
        {
            auto in          = std::make_shared<ContractionInputs>();
            in->Synchronizer = &sync[rank][slot];
            devices[rank]->inputArr.push_back(in);
        }
    auto fused = makeFused(FusedA2A::GemmA2A, 2, 256, 128);

    // Launch 5 uses slot 5 % 2 = 1 of the rank.
    ContractionInputs scratch;
    auto const*       out = rankInputs(scratch, fused, devices, 1, 5);
    ASSERT_EQ(out, &scratch);
    EXPECT_EQ(scratch.Synchronizer, &sync[1][1]);
    EXPECT_EQ(scratch.fusedA2ACounter, &sync[1][1]);
    EXPECT_EQ(scratch.fusedA2AMyRank, 1u);
    EXPECT_EQ(scratch.fusedA2ADrain, uint32_t(FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND));

    // Launch 4 uses slot 0, here of rank 0.
    ContractionInputs scratch0;
    ASSERT_EQ(rankInputs(scratch0, fused, devices, 0, 4), &scratch0);
    EXPECT_EQ(scratch0.Synchronizer, &sync[0][0]);
    EXPECT_EQ(scratch0.fusedA2ACounter, &sync[0][0]);
    EXPECT_EQ(scratch0.fusedA2AMyRank, 0u);
    EXPECT_EQ(scratch0.fusedA2ADrain, uint32_t(FUSED_A2A_DRAIN_RECV | FUSED_A2A_DRAIN_SEND));
}

// Unfused problems get the slot's own inputs and leave the scratch copy alone. A context on
// the default stream makes no device call, so this needs no device.
TEST(DeviceContextFusedState, RankInputsOfUnfusedProblemsReturnTheSlot)
{
    std::vector<std::shared_ptr<DeviceContext>> devices{std::make_shared<DeviceContext>(0, true),
                                                        std::make_shared<DeviceContext>(0, true)};
    std::vector<std::shared_ptr<ContractionInputs>> slots[2];
    for(size_t rank = 0; rank < 2; rank++)
        for(size_t slot = 0; slot < 3; slot++)
        {
            slots[rank].push_back(std::make_shared<ContractionInputs>());
            devices[rank]->inputArr.push_back(slots[rank].back());
        }
    auto plain
        = ContractionProblemGemm::GEMM(false, false, 64, 64, 64, 64, 64, 64, 0.0, false, 1);

    int               marker = 0;
    ContractionInputs scratch;
    scratch.Synchronizer    = &marker;
    scratch.fusedA2ACounter = &marker;
    scratch.fusedA2AMyRank  = 77;
    scratch.fusedA2ADrain   = 55;
    for(size_t rank = 0; rank < 2; rank++)
        for(size_t launch = 0; launch < 7; launch++)
        {
            ProblemInputs const* expected = slots[rank][launch % 3].get();
            EXPECT_EQ(rankInputs(scratch, plain, devices, rank, launch), expected)
                << "rank " << rank << ", launch " << launch;
        }
    EXPECT_EQ(scratch.Synchronizer, &marker);
    EXPECT_EQ(scratch.fusedA2ACounter, &marker);
    EXPECT_EQ(scratch.fusedA2AMyRank, 77u);
    EXPECT_EQ(scratch.fusedA2ADrain, 55u);
}

TEST(DeviceContextFusedState, ResetCommBuffersClearsFlagsAndPoisonsGatherBuffers)
{
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";

    auto expectAll = [](void* dev, size_t bytes, uint8_t value) {
        std::vector<uint8_t> host(bytes);
        ASSERT_EQ(hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(std::count(host.begin(), host.end(), value), static_cast<long>(bytes));
    };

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
        DeviceBuffer a2aBuf(bufBytes);
        DeviceBuffer sync(syncBytes);
        ASSERT_EQ(a2aBuf.status, hipSuccess);
        ASSERT_EQ(sync.status, hipSuccess);
        ASSERT_EQ(hipMemset(a2aBuf.ptr, 0x5A, bufBytes), hipSuccess);
        ASSERT_EQ(hipMemset(sync.ptr, 0x5A, syncBytes), hipSuccess);
        ASSERT_EQ(hipMemset(devices[0]->commFlags, 0x5A, kCommFlagsBytes), hipSuccess);
        auto in          = std::make_shared<ContractionInputs>();
        in->a2aBuf       = a2aBuf.ptr;
        in->Synchronizer = sync.ptr;
        devices[0]->inputArr.push_back(in);

        resetCommBuffers(fused, devices);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        expectAll(devices[0]->commFlags, kCommFlagsBytes, 0);
        expectAll(sync.ptr, syncBytes, 0);
        expectAll(a2aBuf.ptr, bufBytes, mode == FusedA2A::GemmA2A ? 0 : 0xC7);

        EXPECT_EQ(a2aBuf.release(), hipSuccess);
        EXPECT_EQ(sync.release(), hipSuccess);
    }

    // Unfused problems leave the buffers alone (and need no devices).
    auto plain
        = ContractionProblemGemm::GEMM(false, false, 64, 64, 64, 64, 64, 64, 0.0, false, 1);
    EXPECT_NO_THROW(resetCommBuffers(plain, {}));

    // With a device and buffers, every byte keeps its value.
    {
        const size_t                                bytes = 256;
        std::vector<std::shared_ptr<DeviceContext>> devices{
            std::make_shared<DeviceContext>(0, false, kCommFlagsBytes)};
        DeviceBuffer a2aBuf(bytes);
        DeviceBuffer sync(bytes);
        ASSERT_EQ(a2aBuf.status, hipSuccess);
        ASSERT_EQ(sync.status, hipSuccess);
        ASSERT_EQ(hipMemset(a2aBuf.ptr, 0x5A, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(sync.ptr, 0x5A, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(devices[0]->commFlags, 0x5A, kCommFlagsBytes), hipSuccess);
        auto in          = std::make_shared<ContractionInputs>();
        in->a2aBuf       = a2aBuf.ptr;
        in->Synchronizer = sync.ptr;
        devices[0]->inputArr.push_back(in);

        EXPECT_NO_THROW(resetCommBuffers(plain, devices));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        expectAll(devices[0]->commFlags, kCommFlagsBytes, 0x5A);
        expectAll(sync.ptr, bytes, 0x5A);
        expectAll(a2aBuf.ptr, bytes, 0x5A);

        EXPECT_EQ(a2aBuf.release(), hipSuccess);
        EXPECT_EQ(sync.release(), hipSuccess);
    }
}
