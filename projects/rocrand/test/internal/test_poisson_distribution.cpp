// Copyright (c) 2017-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "test_common.hpp"
#include "test_rocrand_common.hpp"
#include <gtest/gtest.h>
#include <stdio.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <random>
#include <variant>
#include <vector>

#include <rng/distribution/poisson.hpp>

using namespace rocrand_impl::host;

class poisson_distribution_tests : public ::testing::TestWithParam<double>
{};

TEST_P(poisson_distribution_tests, mean_var)
{
    const double lambda = GetParam();

    std::random_device rd;
    std::mt19937       gen(rd());

    using distribution_factory_t = discrete_distribution_factory<DISCRETE_METHOD_ALIAS, true>;

    unsigned int              size;
    unsigned int              offset;
    const std::vector<double> poisson_probabilities
        = calculate_poisson_probabilities(lambda, size, offset);
    rocrand_discrete_distribution_st discrete_dist;
    ROCRAND_CHECK(
        distribution_factory_t::create(poisson_probabilities, size, offset, discrete_dist));

    poisson_distribution<DISCRETE_METHOD_ALIAS> dis(discrete_dist);

    const size_t samples_count = static_cast<size_t>(std::max(2.0, sqrt(lambda))) * 100000;
    std::vector<unsigned int> values(samples_count);

    for(size_t si = 0; si < samples_count; si++)
    {
        const unsigned int v = dis(static_cast<unsigned int>(gen()));
        values[si]           = v;
    }

    distribution_factory_t::deallocate(discrete_dist);

    const double mean     = get_mean(values);
    const double variance = get_variance(values, mean);

    EXPECT_NEAR(mean, lambda, std::max(1.0, lambda * 1e-2));
    EXPECT_NEAR(variance, lambda, std::max(1.0, lambda * 1e-2));
}

TEST_P(poisson_distribution_tests, histogram_compare)
{
    const double lambda = GetParam();

    const unsigned int seed = std::random_device{}();
    SCOPED_TRACE(testing::Message() << "with seed = " << seed);
    std::mt19937 gen(seed);

    using distribution_factory_t = discrete_distribution_factory<DISCRETE_METHOD_ALIAS, true>;
    unsigned int              size;
    unsigned int              offset;
    const std::vector<double> poisson_probabilities
        = calculate_poisson_probabilities(lambda, size, offset);
    rocrand_discrete_distribution_st discrete_dist;
    ROCRAND_CHECK(
        distribution_factory_t::create(poisson_probabilities, size, offset, discrete_dist));

    poisson_distribution<DISCRETE_METHOD_ALIAS> dis(discrete_dist);

    const size_t samples_count = static_cast<size_t>(std::max(2.0, sqrt(lambda))) * 100000;
    const size_t bin_size      = static_cast<size_t>(std::max(2.0, sqrt(lambda)));
    const size_t bins_count    = static_cast<size_t>((2.0 * lambda + 10.0) / bin_size);
    std::vector<unsigned int> histogram_rocrand(bins_count);

    for(size_t si = 0; si < samples_count; si++)
    {
        const unsigned int v   = dis(static_cast<unsigned int>(gen()));
        const size_t       bin = v / bin_size;
        if(bin < bins_count)
        {
            histogram_rocrand[bin]++;
        }
    }

    distribution_factory_t::deallocate(discrete_dist);

    // for small lambda, histogram test is inaccurate due to relatively large bins
    // for large lambda, expected value calculation is inaccurate due to non-finite terms
    if(lambda <= 50.0)
    {
        for(size_t bi = 0; bi < bins_count; bi++)
        {
            const unsigned int h   = histogram_rocrand[bi];
            double             tmp = 0.0;
            for(size_t i = 0; i < bin_size; ++i)
            {
                const int k = bi * bin_size + i;
                tmp += std::pow(lambda, k) * std::exp(-lambda) / std::tgamma(k + 1.0);
            }
            const unsigned int actual = std::roundl(samples_count * tmp);

            // Very loose comparison
            EXPECT_NEAR(h, actual, std::max(samples_count * 1e-3, actual * 1e-1));
        }
    }
    else
    {
        std::poisson_distribution<unsigned int> host_dis(lambda);
        std::vector<unsigned int>               histogram_stl(bins_count);
        for(size_t si = 0; si < samples_count; si++)
        {
            const unsigned int v   = host_dis(gen);
            const size_t       bin = v / bin_size;
            if(bin < bins_count)
            {
                histogram_stl[bin]++;
            }
        }

        // Very loose comparison
        for(size_t bi = 0; bi < bins_count; bi++)
        {
            const unsigned int h0 = histogram_rocrand[bi];
            const unsigned int h1 = histogram_stl[bi];
            EXPECT_NEAR(h0, h1, std::max(samples_count * 1e-3, std::max(h0, h1) * 1e-1));
        }
    }
}

const double lambdas[] = {1.0, 5.5, 20.0, 100.0, 1234.5, 5000.0};

INSTANTIATE_TEST_SUITE_P(poisson_distribution_tests,
                         poisson_distribution_tests,
                         ::testing::ValuesIn(lambdas),
                         lambda_param_name);

// A host-side system containing definitions of two fake streams,
// one blocking and one non-blocking, used by the test below. It hands
// each enqueued host function to on_launch (instead of running it),
// to allow the test to control when and on which thread it runs.
struct deferred_host_func_system
{
    static inline const hipStream_t blocking_stream
        = reinterpret_cast<hipStream_t>(std::uintptr_t{1});
    static inline const hipStream_t non_blocking_stream
        = reinterpret_cast<hipStream_t>(std::uintptr_t{2});

    static inline std::function<rocrand_status(hipHostFn_t, void*)> on_launch;

    static constexpr bool is_device()
    {
        return false;
    }

    static rocrand_status launch_host_func(hipStream_t, hipHostFn_t fn, void* user_data)
    {
        return on_launch(fn, user_data);
    }

    static rocrand_status is_host_func_blocking(hipStream_t stream, bool& is_blocking)
    {
        is_blocking = stream == blocking_stream;
        return ROCRAND_STATUS_SUCCESS;
    }

    static rocrand_status is_stream_capturing(hipStream_t, bool& is_capturing)
    {
        is_capturing = false;
        return ROCRAND_STATUS_SUCCESS;
    }
};

// A table update enqueued on a blocking stream must not take the manager's lock, even if
// set_stream switches to a non-blocking stream before the update runs. Before the fix, the
// update read the flag of the new (non-blocking) stream, so it waited for the lock that
// get_distribution holds while it enqueues the next update. The test detects that wait as
// a timeout.
TEST(poisson_distribution_manager_tests, set_stream_keeps_locking_of_pending_update)
{
    using system_t  = deferred_host_func_system;
    using manager_t = poisson_distribution_manager<DISCRETE_METHOD_ALIAS, system_t>;

    manager_t manager;

    hipHostFn_t first_fn   = nullptr;
    void*       first_data = nullptr;
    system_t::on_launch    = [&](hipHostFn_t fn, void* user_data)
    {
        first_fn   = fn;
        first_data = user_data;
        return ROCRAND_STATUS_SUCCESS;
    };

    ROCRAND_CHECK(manager.set_stream(system_t::blocking_stream));
    ASSERT_TRUE(std::holds_alternative<manager_t::distribution_t>(manager.get_distribution(10.0)));
    ASSERT_NE(first_fn, nullptr);

    ROCRAND_CHECK(manager.set_stream(system_t::non_blocking_stream));

    // Called by get_distribution while it holds the lock: run the first update on another
    // thread and check that it finishes without waiting for the lock.
    std::future<void> first_run;
    bool              first_finished_while_locked = false;
    hipHostFn_t       second_fn                   = nullptr;
    void*             second_data                 = nullptr;

    system_t::on_launch = [&](hipHostFn_t fn, void* user_data)
    {
        first_run = std::async(std::launch::async, first_fn, first_data);
        first_finished_while_locked
            = first_run.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        second_fn   = fn;
        second_data = user_data;
        return ROCRAND_STATUS_SUCCESS;
    };

    ASSERT_TRUE(std::holds_alternative<manager_t::distribution_t>(manager.get_distribution(20.0)));

    // The lock is released now, so the first update finishes in either case.
    first_run.wait();
    ASSERT_NE(second_fn, nullptr);
    second_fn(second_data);
    system_t::on_launch = nullptr;

    EXPECT_TRUE(first_finished_while_locked);
}
