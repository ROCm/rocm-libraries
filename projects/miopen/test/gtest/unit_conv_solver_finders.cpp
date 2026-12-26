/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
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

#include <miopen/conv/solver_finders.hpp>

#include <gtest/gtest.h>

#include <vector>

using CPU_UnitConvSolverFinders_NONE = ::testing::TestWithParam<int>;

TEST_P(CPU_UnitConvSolverFinders_NONE, SlowSolverStopsAtTimeLimit)
{
    int calls                  = 0;
    std::vector<float> samples = {999.0f, 888.0f};
    const float elapsed        = miopen::conv::TimeInvokerRuns(
        [&]() {
            ++calls;
            return 2000.0f;
        },
        samples);

    // 3 runs * 2000 ms = 6000 ms >= 5000 ms -> stops after 3 runs (1 warmup + 2 samples).
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(samples, (std::vector<float>{2000.0f, 2000.0f}));
    EXPECT_FLOAT_EQ(elapsed, 2000.0f);
}

TEST_P(CPU_UnitConvSolverFinders_NONE, SingleSlowRunExceedsTimeLimit)
{
    int calls                  = 0;
    std::vector<float> samples = {999.0f, 888.0f};
    const float elapsed        = miopen::conv::TimeInvokerRuns(
        [&]() {
            ++calls;
            return 6000.0f;
        },
        samples);

    // Warmup alone exceeds 5000 ms -> stops after 1 run, returns warmup elapsed time.
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(samples.empty());
    EXPECT_FLOAT_EQ(elapsed, 6000.0f);
}

TEST_P(CPU_UnitConvSolverFinders_NONE, BoundaryExactTimeLimitStops)
{
    int calls = 0;
    std::vector<float> samples;
    const float elapsed = miopen::conv::TimeInvokerRuns(
        [&]() {
            ++calls;
            return 1000.0f;
        },
        samples);

    // 5 runs * 1000 ms = 5000 ms (total_elapsed < 5000.0f becomes false) -> 1 warmup + 4 samples.
    EXPECT_EQ(calls, 5);
    EXPECT_EQ(samples.size(), 4u);
    EXPECT_FLOAT_EQ(elapsed, 1000.0f);
}

TEST_P(CPU_UnitConvSolverFinders_NONE, SmallSampleOutlierFiltering)
{
    // 2 samples (3 runs total): warmup 2000 ms, samples {1500, 2000} -> cumulative 5500 ms.
    {
        const std::vector<float> times = {2000.0f, 1500.0f, 2000.0f};
        std::size_t idx                = 0;
        std::vector<float> samples;
        const float elapsed =
            miopen::conv::TimeInvokerRuns([&]() { return times.at(idx++); }, samples);

        EXPECT_EQ(idx, 3u);
        EXPECT_EQ(samples, (std::vector<float>{1500.0f, 2000.0f}));
        EXPECT_FLOAT_EQ(elapsed, 1750.0f);
    }

    // 3 samples (4 runs total): warmup 1500 ms, samples {1000, 1000, 3000} -> cumulative 6500 ms.
    // MAD on {1000, 1000, 3000} is 0 -> all 3 samples retained, mean = 5000 / 3.
    {
        const std::vector<float> times = {1500.0f, 1000.0f, 1000.0f, 3000.0f};
        std::size_t idx                = 0;
        std::vector<float> samples;
        const float elapsed =
            miopen::conv::TimeInvokerRuns([&]() { return times.at(idx++); }, samples);

        EXPECT_EQ(idx, 4u);
        EXPECT_EQ(samples, (std::vector<float>{1000.0f, 1000.0f, 3000.0f}));
        EXPECT_FLOAT_EQ(elapsed, 5000.0f / 3.0f);
    }
}

TEST_P(CPU_UnitConvSolverFinders_NONE, FastSolverRunsAllMaxRunsAndFiltersOutlier)
{
    const std::vector<float> times = {50.0f, 10.0f, 12.0f, 11.0f, 10.0f, 500.0f, 11.0f, 12.0f};
    std::size_t idx                = 0;
    std::vector<float> samples;
    const float elapsed = miopen::conv::TimeInvokerRuns([&]() { return times.at(idx++); }, samples);

    // Total = 616 ms < 5000 ms -> all 8 runs execute; samples keeps chronological order.
    EXPECT_EQ(idx, 8u);
    EXPECT_EQ(samples, (std::vector<float>{10.0f, 12.0f, 11.0f, 10.0f, 500.0f, 11.0f, 12.0f}));
    EXPECT_FLOAT_EQ(elapsed, (10.0f + 12.0f + 11.0f + 10.0f + 11.0f + 12.0f) / 6.0f);
}

TEST_P(CPU_UnitConvSolverFinders_NONE, WarmupElapsedCountsTowardTimeLimit)
{
    // Warmup already used 3500 ms; 1st sample takes 2000 ms -> cumulative 5500 ms >= 5000 ms.
    {
        int calls = 0;
        std::vector<float> samples;
        const float elapsed = miopen::conv::TimeInvokerRuns(
            [&]() {
                ++calls;
                return 2000.0f;
            },
            samples,
            3500.0f);

        EXPECT_EQ(calls, 1);
        EXPECT_EQ(samples, (std::vector<float>{2000.0f}));
        EXPECT_FLOAT_EQ(elapsed, 2000.0f);
    }

    // Warmup alone already exceeded 5000 ms -> 0 additional runs, returns warmup time.
    {
        int calls = 0;
        std::vector<float> samples;
        const float elapsed = miopen::conv::TimeInvokerRuns(
            [&]() {
                ++calls;
                return 100.0f;
            },
            samples,
            5500.0f);

        EXPECT_EQ(calls, 0);
        EXPECT_TRUE(samples.empty());
        EXPECT_FLOAT_EQ(elapsed, 5500.0f);
    }
}

TEST_P(CPU_UnitConvSolverFinders_NONE, SearchCutoffEarlyBreak)
{
    {
        int calls = 0;
        std::vector<float> samples;
        const float elapsed = miopen::conv::TimeInvokerRuns(
            [&]() {
                ++calls;
                return 250.0f;
            },
            samples,
            std::nullopt,
            [](float first_sample) { return first_sample > 100.0f; });

        // Warmup (i=0) + 1st sample (i=1) -> should_skip triggers break.
        EXPECT_EQ(calls, 2);
        EXPECT_EQ(samples, (std::vector<float>{250.0f}));
        EXPECT_FLOAT_EQ(elapsed, 250.0f);
    }

    // should_skip returns false -> invoked once (at i == 1) and all 8 runs execute.
    {
        int calls      = 0;
        int skip_calls = 0;
        std::vector<float> samples;
        const float elapsed = miopen::conv::TimeInvokerRuns(
            [&]() {
                ++calls;
                return 10.0f;
            },
            samples,
            std::nullopt,
            [&](float first_sample) {
                ++skip_calls;
                EXPECT_FLOAT_EQ(first_sample, 10.0f);
                return false;
            });

        EXPECT_EQ(skip_calls, 1);
        EXPECT_EQ(calls, 8);
        EXPECT_EQ(samples.size(), 7u);
        EXPECT_FLOAT_EQ(elapsed, 10.0f);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_UnitConvSolverFinders_NONE, ::testing::Values(0));
