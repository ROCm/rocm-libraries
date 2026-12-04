// Copyright (c) 2017-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include <gtest/gtest.h>
#include <stdio.h>

#include <cmath>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include <hip/hip_runtime.h>

#include <rocrand/rocrand.h>
#include <rocrand/rocrand_kernel.h>

#include "test_common.hpp"
#include "test_rocrand_common.hpp"

template<class GeneratorState>
__global__
void rocrand_init_kernel(GeneratorState*    states,
                         const size_t       states_size,
                         unsigned long long seed,
                         unsigned long long offset)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int subsequence = state_id;
    if(state_id < states_size)
    {
        GeneratorState state;
        rocrand_init(seed, subsequence, offset, &state);
        states[state_id] = state;
    }
}

template<class GeneratorState>
__global__
void rocrand_kernel(unsigned int* output, const size_t size)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 123ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        output[index] = rocrand(&state);
        index += global_size;
    }
}

template<class GeneratorState>
__global__
void rocrand_uniform_kernel(float* output, const size_t size)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 234ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        output[index] = rocrand_uniform(&state);
        index += global_size;
    }
}

template<class GeneratorState>
__global__
void rocrand_normal_kernel(float* output, const size_t size)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 345ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        if(index % 3 == 0)
            output[index] = rocrand_normal2(&state).x;
        else if(index % 3 == 1)
            output[index] = rocrand_normal2(&state).y;
        else
            output[index] = rocrand_normal(&state);
        index += global_size;
    }
}

template<class GeneratorState>
__global__
void rocrand_log_normal_kernel(float* output, const size_t size)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 456ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        if(index % 3 == 0)
            output[index] = rocrand_log_normal2(&state, 1.6f, 0.25f).x;
        else if(index % 3 == 1)
            output[index] = rocrand_log_normal2(&state, 1.6f, 0.25f).y;
        else
            output[index] = rocrand_log_normal(&state, 1.6f, 0.25f);
        index += global_size;
    }
}

template<class GeneratorState>
__global__
void rocrand_poisson_kernel(unsigned int* output, const size_t size, double lambda)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 234ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        output[index] = rocrand_poisson(&state, lambda);
        index += global_size;
    }
}

template<class GeneratorState>
__global__
void rocrand_discrete_kernel(unsigned int*                 output,
                             const size_t                  size,
                             rocrand_discrete_distribution discrete_distribution)
{
    const unsigned int state_id    = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int global_size = gridDim.x * blockDim.x;

    GeneratorState     state;
    const unsigned int subsequence = state_id;
    rocrand_init(0, subsequence, 234ULL, &state);

    unsigned int index = state_id;
    while(index < size)
    {
        output[index] = rocrand_discrete(&state, discrete_distribution);
        index += global_size;
    }
}

TEST(rocrand_kernel_xorwow, rocrand_state_xorwow_type)
{
    typedef rocrand_state_xorwow state_type;
    EXPECT_EQ(sizeof(state_type), 10 * sizeof(unsigned int));
    EXPECT_EQ(sizeof(state_type[32]), 32 * sizeof(rocrand_state_xorwow));
    EXPECT_TRUE(std::is_trivially_copyable<state_type>::value);
    EXPECT_TRUE(std::is_trivially_destructible<state_type>::value);
}

TEST(rocrand_kernel_xorwow, rocrand_init)
{
    // Just get access to internal state
    class rocrand_state_xorwow_test : public rocrand_state_xorwow
    {
        typedef rocrand_state_xorwow::xorwow_state internal_state_type;

    public:
        rocrand_state_xorwow_test() {}

        internal_state_type internal_state() const
        {
            return m_state;
        }
    };

    typedef rocrand_state_xorwow      state_type;
    typedef rocrand_state_xorwow_test state_type_test;

    unsigned long long seed   = 0xdeadbeefbeefdeadULL;
    unsigned long long offset = 345678ULL;

    const size_t states_size = 256;
    state_type*  states;
    HIP_CHECK(hipMallocHelper(&states, states_size * sizeof(state_type)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_init_kernel),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       states,
                       states_size,
                       seed,
                       offset);
    HIP_CHECK(hipGetLastError());

    std::vector<state_type_test> states_host(states_size);
    HIP_CHECK(hipMemcpy(states_host.data(),
                        states,
                        states_size * sizeof(state_type),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(states));

    for(size_t si = 1; si < states_size; si++)
    {
        auto s0 = states_host[si - 1].internal_state();
        auto s1 = states_host[si].internal_state();
        EXPECT_NE(s0.x[0], s1.x[0]);
        EXPECT_NE(s0.x[1], s1.x[1]);
        EXPECT_NE(s0.x[2], s1.x[2]);
        EXPECT_NE(s0.x[3], s1.x[3]);
        EXPECT_NE(s0.x[4], s1.x[4]);

        // same values because d depends on seed and offset, but not subsequence
        EXPECT_EQ(s0.d, s1.d);
    }
}

TEST(rocrand_kernel_xorwow, rocrand)
{
    typedef rocrand_state_xorwow state_type;

    const size_t  output_size = 8192;
    unsigned int* output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(unsigned int)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size);
    HIP_CHECK(hipGetLastError());

    std::vector<unsigned int> output_host(output_size);
    HIP_CHECK(hipMemcpy(output_host.data(),
                        output,
                        output_size * sizeof(unsigned int),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v) / UINT_MAX;
    }
    mean = mean / output_size;
    EXPECT_NEAR(mean, 0.5, 0.1);
}

TEST(rocrand_kernel_xorwow, rocrand_same_as_host)
{
    // Every number of the device engine must be the number of the host engine,
    // whatever instructions the device code uses for the xorshift step.
    typedef rocrand_state_xorwow state_type;

    const unsigned int states      = 256;
    const size_t       output_size = states * 4096;
    unsigned int*      output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(unsigned int)));

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_kernel<state_type>),
                       dim3(states / 64),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size);
    HIP_CHECK(hipGetLastError());

    std::vector<unsigned int> output_host(output_size);
    HIP_CHECK(hipMemcpy(output_host.data(),
                        output,
                        output_size * sizeof(unsigned int),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(output));

    size_t mismatches = 0;
    for(unsigned int state_id = 0; state_id < states; state_id++)
    {
        state_type state;
        rocrand_init(0, state_id, 123ULL, &state); // as rocrand_kernel does
        for(size_t index = state_id; index < output_size; index += states)
        {
            mismatches += output_host[index] != rocrand(&state);
        }
    }
    EXPECT_EQ(mismatches, size_t{0});
}

// One rocrand_normal call that generates (two XORWOW steps and a Box-Muller pair) and one that
// returns the kept float, from the raw state words in[10 * i ...]. The words after each call go
// to out, the two results to normal; the pair of the same state computed with two rocrand()
// calls and normal_distribution2 goes to expected. One rocrand_normal2 call on the same state: its
// words go to out2, its pair to normal2.
__global__
void rocrand_normal_pair_step_kernel(const unsigned int* in,
                                     unsigned int*       out,
                                     float*              normal,
                                     float*              expected,
                                     unsigned int*       out2,
                                     float*              normal2,
                                     const size_t        states)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= states)
    {
        return;
    }
    rocrand_state_xorwow state;
    memcpy(&state, in + 10 * i, sizeof(state));
    rocrand_state_xorwow copy  = state;
    rocrand_state_xorwow copy2 = state;
    const float2         p     = rocrand_normal2(&copy2);
    normal2[2 * i]             = p.x;
    normal2[2 * i + 1]         = p.y;
    memcpy(out2 + 10 * i, &copy2, sizeof(copy2));
    normal[2 * i] = rocrand_normal(&state);
    memcpy(out + 20 * i, &state, sizeof(state));
    normal[2 * i + 1] = rocrand_normal(&state);
    memcpy(out + 20 * i + 10, &state, sizeof(state));
    const unsigned int n1 = rocrand(&copy);
    const unsigned int n2 = rocrand(&copy);
    const float2       r  = rocrand_device::detail::normal_distribution2(n1, n2);
    expected[2 * i]       = r.x;
    expected[2 * i + 1]   = r.y;
}

TEST(rocrand_kernel_xorwow, rocrand_normal_pair_step_same_as_host)
{
    // The XORWOW step that rocrand_normal makes on the device (two numbers at once on some
    // targets) must give the state words of two host next() calls, and the Box-Muller pair of
    // the two numbers; the second call returns the kept float and restores the marker.
    // rocrand_normal2 must make the same step and pair and leave the kept-float word alone.
    // States: zero, every single bit of d and x[0..4] (a basis of the xorshift part, which is
    // linear over GF(2)), and random states.
    static_assert(sizeof(rocrand_state_xorwow) == 40, "the 40-byte XORWOW state");
    constexpr unsigned int    no_float      = 0x4eff8000u; // (float)ROCRAND_NAN_FLOAT
    constexpr size_t          random_states = size_t{1} << 22;
    std::vector<unsigned int> in;
    auto                      add = [&](unsigned int d, const unsigned int(&x)[5])
    {
        const unsigned int w[10] = {0, 0, no_float, d, x[0], x[1], x[2], x[3], x[4], 0};
        in.insert(in.end(), w, w + 10);
    };
    add(0, {0, 0, 0, 0, 0});
    for(unsigned int word = 0; word < 6; word++)
    {
        for(unsigned int bit = 0; bit < 32; bit++)
        {
            unsigned int x[5]             = {0, 0, 0, 0, 0};
            unsigned int d                = 0;
            (word == 0 ? d : x[word - 1]) = 1u << bit;
            add(d, x);
        }
    }
    std::mt19937 engine(299);
    for(size_t i = 0; i < random_states; i++)
    {
        const unsigned int d = engine();
        unsigned int       x[5];
        for(unsigned int& w : x)
        {
            w = engine();
        }
        add(d, x);
    }
    const size_t states = in.size() / 10;

    unsigned int* d_in;
    unsigned int* d_out;
    float*        d_normal;
    float*        d_expected;
    unsigned int* d_out2;
    float*        d_normal2;
    HIP_CHECK(hipMallocHelper(&d_in, in.size() * sizeof(unsigned int)));
    HIP_CHECK(hipMallocHelper(&d_out, 2 * in.size() * sizeof(unsigned int)));
    HIP_CHECK(hipMallocHelper(&d_normal, 2 * states * sizeof(float)));
    HIP_CHECK(hipMallocHelper(&d_expected, 2 * states * sizeof(float)));
    HIP_CHECK(hipMallocHelper(&d_out2, in.size() * sizeof(unsigned int)));
    HIP_CHECK(hipMallocHelper(&d_normal2, 2 * states * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, in.data(), in.size() * sizeof(unsigned int), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(rocrand_normal_pair_step_kernel,
                       dim3((states + 255) / 256),
                       dim3(256),
                       0,
                       0,
                       d_in,
                       d_out,
                       d_normal,
                       d_expected,
                       d_out2,
                       d_normal2,
                       states);
    HIP_CHECK(hipGetLastError());
    std::vector<unsigned int> out(2 * in.size());
    std::vector<unsigned int> normal(2 * states), expected(2 * states);
    HIP_CHECK(
        hipMemcpy(out.data(), d_out, out.size() * sizeof(unsigned int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(normal.data(), d_normal, normal.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(expected.data(), d_expected, expected.size() * 4, hipMemcpyDeviceToHost));
    std::vector<unsigned int> out2(in.size());
    std::vector<unsigned int> normal2(2 * states);
    HIP_CHECK(
        hipMemcpy(out2.data(), d_out2, out2.size() * sizeof(unsigned int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(normal2.data(), d_normal2, normal2.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_normal));
    HIP_CHECK(hipFree(d_expected));
    HIP_CHECK(hipFree(d_out2));
    HIP_CHECK(hipFree(d_normal2));

    size_t               word_mismatches = 0, value_mismatches = 0;
    rocrand_state_xorwow host;
    for(size_t i = 0; i < states; i++)
    {
        memcpy(&host, in.data() + 10 * i, sizeof(host));
        rocrand(&host);
        rocrand(&host);
        unsigned int want[10];
        memcpy(want, &host, sizeof(host));
        // rocrand_normal2: the step, with the kept-float word as it was (no_float)
        for(unsigned int w = 0; w < 10; w++)
        {
            word_mismatches += out2[10 * i + w] != want[w];
        }
        value_mismatches += normal2[2 * i] != expected[2 * i];
        value_mismatches += normal2[2 * i + 1] != expected[2 * i + 1];
        // after the first call: the second value of the pair is kept
        want[2] = expected[2 * i + 1];
        for(unsigned int w = 0; w < 10; w++)
        {
            word_mismatches += out[20 * i + w] != want[w];
        }
        // after the second call: the same words, with the marker back
        want[2] = no_float;
        for(unsigned int w = 0; w < 10; w++)
        {
            word_mismatches += out[20 * i + 10 + w] != want[w];
        }
        value_mismatches += normal[2 * i] != expected[2 * i];
        value_mismatches += normal[2 * i + 1] != expected[2 * i + 1];
    }
    EXPECT_EQ(word_mismatches, size_t{0});
    EXPECT_EQ(value_mismatches, size_t{0});
}

TEST(rocrand_kernel_xorwow, rocrand_uniform)
{
    typedef rocrand_state_xorwow state_type;

    const size_t output_size = 8192;
    float*       output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(float)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_uniform_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size);
    HIP_CHECK(hipGetLastError());

    std::vector<float> output_host(output_size);
    HIP_CHECK(
        hipMemcpy(output_host.data(), output, output_size * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v);
    }
    mean = mean / output_size;
    EXPECT_NEAR(mean, 0.5, 0.1);
}

TEST(rocrand_kernel_xorwow, rocrand_normal)
{
    typedef rocrand_state_xorwow state_type;

    const size_t output_size = 8192;
    float*       output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(float)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_normal_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size);
    HIP_CHECK(hipGetLastError());

    std::vector<float> output_host(output_size);
    HIP_CHECK(
        hipMemcpy(output_host.data(), output, output_size * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v);
    }
    mean = mean / output_size;
    EXPECT_NEAR(mean, 0.0, 0.2);

    double stddev = 0;
    for(auto v : output_host)
    {
        stddev += std::pow(static_cast<double>(v) - mean, 2);
    }
    stddev = stddev / output_size;
    EXPECT_NEAR(stddev, 1.0, 0.2);
}

TEST(rocrand_kernel_xorwow, rocrand_log_normal)
{
    typedef rocrand_state_xorwow state_type;

    const size_t output_size = 8192;
    float*       output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(float)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_log_normal_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size);
    HIP_CHECK(hipGetLastError());

    std::vector<float> output_host(output_size);
    HIP_CHECK(
        hipMemcpy(output_host.data(), output, output_size * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v);
    }
    mean = mean / output_size;

    double stddev = 0;
    for(auto v : output_host)
    {
        stddev += std::pow(v - mean, 2);
    }
    stddev = std::sqrt(stddev / output_size);

    double logmean = std::log(mean * mean / std::sqrt(stddev + mean * mean));
    double logstd  = std::sqrt(std::log(1.0f + stddev / (mean * mean)));

    EXPECT_NEAR(1.6, logmean, 1.6 * 0.2);
    EXPECT_NEAR(0.25, logstd, 0.25 * 0.2);
}

class rocrand_kernel_xorwow_poisson : public ::testing::TestWithParam<double>
{};

TEST_P(rocrand_kernel_xorwow_poisson, rocrand_poisson)
{
    typedef rocrand_state_xorwow state_type;

    const double lambda = GetParam();

    const size_t  output_size = 8192;
    unsigned int* output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(unsigned int)));
    HIP_CHECK(hipDeviceSynchronize());

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_poisson_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size,
                       lambda);
    HIP_CHECK(hipGetLastError());

    std::vector<unsigned int> output_host(output_size);
    HIP_CHECK(hipMemcpy(output_host.data(),
                        output,
                        output_size * sizeof(unsigned int),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v);
    }
    mean = mean / output_size;

    double variance = 0;
    for(auto v : output_host)
    {
        variance += std::pow(v - mean, 2);
    }
    variance = variance / output_size;

    EXPECT_NEAR(mean, lambda, std::max(1.0, lambda * 1e-1));
    EXPECT_NEAR(variance, lambda, std::max(1.0, lambda * 1e-1));
}

TEST_P(rocrand_kernel_xorwow_poisson, rocrand_discrete)
{
    typedef rocrand_state_xorwow state_type;

    const double lambda = GetParam();

    const size_t  output_size = 8192;
    unsigned int* output;
    HIP_CHECK(hipMallocHelper(&output, output_size * sizeof(unsigned int)));
    HIP_CHECK(hipDeviceSynchronize());

    rocrand_discrete_distribution discrete_distribution;
    ROCRAND_CHECK(rocrand_create_poisson_distribution(lambda, &discrete_distribution));

    hipLaunchKernelGGL(HIP_KERNEL_NAME(rocrand_discrete_kernel<state_type>),
                       dim3(4),
                       dim3(64),
                       0,
                       0,
                       output,
                       output_size,
                       discrete_distribution);
    HIP_CHECK(hipGetLastError());

    std::vector<unsigned int> output_host(output_size);
    HIP_CHECK(hipMemcpy(output_host.data(),
                        output,
                        output_size * sizeof(unsigned int),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipFree(output));
    ROCRAND_CHECK(rocrand_destroy_discrete_distribution(discrete_distribution));

    double mean = 0;
    for(auto v : output_host)
    {
        mean += static_cast<double>(v);
    }
    mean = mean / output_size;

    double variance = 0;
    for(auto v : output_host)
    {
        variance += std::pow(v - mean, 2);
    }
    variance = variance / output_size;

    EXPECT_NEAR(mean, lambda, std::max(1.0, lambda * 1e-1));
    EXPECT_NEAR(variance, lambda, std::max(1.0, lambda * 1e-1));
}

const double lambdas[] = {1.0, 5.5, 20.0, 100.0, 1234.5, 5000.0};

INSTANTIATE_TEST_SUITE_P(rocrand_kernel_xorwow_poisson,
                         rocrand_kernel_xorwow_poisson,
                         ::testing::ValuesIn(lambdas));
