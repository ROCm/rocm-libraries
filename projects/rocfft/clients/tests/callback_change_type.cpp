// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "../../shared/hostbuf.h"
#include "../../shared/params_gen.h"
#include "../../shared/rocfft_complex.h"
#include "../../shared/rocfft_object_wrapper.h"
#include "../../shared/rocfft_params.h"

#include "../../shared/accuracy_test.h"
#include "../../shared/fftw_transform.h"
#include "../../shared/rocfft_against_fftw.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <vector>

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(change_type);

// callback functions to cast data from short to float
static const char* load_callback_short_jit = R"(
extern "C"
__device__ float load_callback_short(short* input, size_t offset, void* cbdata, void* sharedMem)
{
    return static_cast<float>(input[offset]);
}

extern "C"
__device__ float2 load_callback_short2(short2* input, size_t offset, void* cbdata, void* sharedMem)
{
    return float2{static_cast<float>(input[offset].x), static_cast<float>(input[offset].y)};
}
)";

class change_type : public ::testing::TestWithParam<fft_params>
{
protected:
    void SetUp() override {}
    void TearDown() override {}

public:
    static std::string TestName(const testing::TestParamInfo<change_type::ParamType>& info)
    {
        return info.param.token();
    }
};

// aim for 1D lengths that might need ordinary Stockham, transpose,
// Bluestein kernels to treat real data as complex
std::vector<std::vector<size_t>> callback_type_sizes = {{4}, {60}, {122}, {220}, {8192}, {4500000}};

// test complex + real forward transforms.  real inverse is not a valid
// test case here, because we're allowed to overwrite input on those.
// the input can't be any smaller than what rocFFT thinks it is,
// because the overwrite will fail.
const static std::vector<std::vector<size_t>> stride_range = {{1}};
INSTANTIATE_TEST_SUITE_P(callback,
                         change_type,
                         ::testing::ValuesIn(param_generator_base(
                             test_prob,
                             {fft_transform_type_complex_forward, fft_transform_type_real_forward},
                             callback_type_sizes,
                             {fft_precision_single},
                             {1},
                             generate_types,
                             stride_range,
                             stride_range,
                             {{0, 0}},
                             {{0, 0}},
                             {fft_placement_notinplace},
                             false,
                             {fft_callback_type_jit})),
                         accuracy_test::TestName);

// run an out-of-place transform that casts input from short to float
TEST_P(change_type, short_to_float)
{
    rocfft_params params(GetParam());

    // input has 2 shorts/floats for complex data, 1 otherwise.
    // output is always complex for these tests.
    const size_t input_complex = params.transform_type != fft_transform_type_real_forward ? 2 : 1;

    // get callback function so we can pass it to rocfft
    params.load_jit_cb_state       = std::make_shared<fft_params::jit_cb_state_t>();
    params.load_jit_cb_state->func = compile_jit_callback(load_callback_short_jit);
    params.load_jit_cb_state->symbol
        = input_complex == 2 ? "load_callback_short2" : "load_callback_short";

    ASSERT_EQ(params.create_plan(), fft_status_success);

    // allocate
    gpubuf               gpu_input;
    gpubuf               gpu_output;
    std::vector<hostbuf> cpu_input(1);
    std::vector<hostbuf> cpu_output(1);

    try
    {
        // gpu input is actually shorts, everything else is float
        ASSERT_EQ(gpu_input.alloc(params.isize[0] * sizeof(short) * input_complex), hipSuccess);
        ASSERT_EQ(gpu_output.alloc(params.osize[0] * sizeof(float) * 2), hipSuccess);
        cpu_input[0].alloc(params.isize[0] * sizeof(float) * input_complex);
        cpu_output[0].alloc(params.osize[0] * sizeof(float) * 2);

        // generate short (16-bit) and float (32-bit) input
        std::mt19937                         gen;
        std::uniform_int_distribution<short> dis(-3, 3);
        std::vector<short>                   cpu_input_short(params.isize[0] * input_complex);
        for(auto& i : cpu_input_short)
            i = dis(gen);

        // copy short input to gpubuf
        ASSERT_EQ(hipMemcpy(gpu_input.data(),
                            cpu_input_short.data(),
                            sizeof(short) * cpu_input_short.size(),
                            hipMemcpyHostToDevice),
                  hipSuccess);

        // convert shorts to floats for FFTW input
        std::copy(cpu_input_short.begin(),
                  cpu_input_short.end(),
                  static_cast<float*>(cpu_input[0].data()));

        // run rocFFT
        void* gpu_input_ptr  = gpu_input.data();
        void* gpu_output_ptr = gpu_output.data();
        ASSERT_EQ(params.execute(&gpu_input_ptr, &gpu_output_ptr), fft_status_success);

        // construct + run FFTW plan
        auto cpu_plan = fftw_plan_via_rocfft<float>(params.length,
                                                    params.istride,
                                                    params.ostride,
                                                    params.nbatch,
                                                    params.idist,
                                                    params.odist,
                                                    params.transform_type,
                                                    cpu_input,
                                                    cpu_output);
        fftw_run<float>(params.transform_type, cpu_plan, cpu_input, cpu_output);

        // copy rocFFT output back to CPU
        std::vector<hostbuf> gpu_output_copy(1);
        gpu_output_copy[0].alloc(gpu_output.size());
        ASSERT_EQ(hipMemcpy(gpu_output_copy[0].data(),
                            gpu_output.data(),
                            gpu_output.size(),
                            hipMemcpyDeviceToHost),
                  hipSuccess);

        auto cpu_output_norm = norm(cpu_output,
                                    params.olength(),
                                    params.nbatch,
                                    params.precision,
                                    params.otype,
                                    params.ostride,
                                    params.odist,
                                    params.ooffset);
        ASSERT_TRUE(std::isfinite(cpu_output_norm.l_2));
        ASSERT_TRUE(std::isfinite(cpu_output_norm.l_inf));

        auto gpu_output_norm = norm(gpu_output_copy,
                                    params.olength(),
                                    params.nbatch,
                                    params.precision,
                                    params.otype,
                                    params.ostride,
                                    params.odist,
                                    params.ooffset);
        ASSERT_TRUE(std::isfinite(gpu_output_norm.l_2));
        ASSERT_TRUE(std::isfinite(gpu_output_norm.l_inf));

        double linf_cutoff
            = type_epsilon(params.precision) * cpu_output_norm.l_inf * log(params.length.front());
        auto diff = distance(cpu_output,
                             gpu_output_copy,
                             params.olength(),
                             params.nbatch,
                             params.precision,
                             params.otype,
                             params.ostride,
                             params.odist,
                             params.otype,
                             params.ostride,
                             params.odist,
                             nullptr,
                             linf_cutoff,
                             params.ioffset,
                             params.ooffset);

        ASSERT_TRUE(diff.l_inf <= linf_cutoff);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// load and store callbacks compiled into one module
static const char* load_store_same_module_jit = R"(
extern "C"
__device__ float2 load_scale2(float2* input, size_t offset, void* cbdata, void* sharedMem)
{
    return float2{input[offset].x * 2.0f, input[offset].y * 2.0f};
}

extern "C"
__device__ void store_scale3(float2* output, size_t offset, float2 element, void* cbdata, void* sharedMem)
{
    output[offset] = float2{element.x * 3.0f, element.y * 3.0f};
}
)";

// Pass the same module as both load and store callback.  Small lengths
// run load and store in one kernel, large lengths in separate kernels.
TEST(callback_jit, same_module_load_and_store)
{
    PROB_SKIP_UNITTEST();
    if(callback_prob_factor == 0)
        GTEST_SKIP() << "callback tests are disabled";

    std::vector<size_t> lengths = {64, 256, 4096};
    if(!quick_tests_only)
        lengths.push_back(1048576);

    try
    {
        const auto code = compile_jit_callback(load_store_same_module_jit);

        for(size_t length : lengths)
        {
            SCOPED_TRACE("length " + std::to_string(length));

            std::vector<std::complex<float>>      host_in(length);
            std::mt19937                          gen;
            std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
            for(auto& x : host_in)
                x = {dis(gen), dis(gen)};

            const size_t bytes = length * sizeof(std::complex<float>);
            gpubuf       gpu_in;
            gpubuf       gpu_out;
            ASSERT_EQ(gpu_in.alloc(bytes), hipSuccess);
            ASSERT_EQ(gpu_out.alloc(bytes), hipSuccess);

            auto run = [&](bool with_callbacks, std::vector<std::complex<float>>& host_out) {
                rocfft_plan_description_wrapper_t desc;
                if(with_callbacks)
                {
                    ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);
                    ASSERT_EQ(rocfft_plan_description_set_load_callback(
                                  desc, "load_scale2", code.data(), code.size(), 0),
                              rocfft_status_success);
                    ASSERT_EQ(rocfft_plan_description_set_store_callback(
                                  desc, "store_scale3", code.data(), code.size(), 0),
                              rocfft_status_success);
                }

                rocfft_plan_wrapper_t plan;
                ASSERT_EQ(plan.alloc_with_err(rocfft_placement_notinplace,
                                              rocfft_transform_type_complex_forward,
                                              rocfft_precision_single,
                                              1,
                                              &length,
                                              1,
                                              desc.get_raw()),
                          rocfft_status_success);

                ASSERT_EQ(hipMemcpy(gpu_in.data(), host_in.data(), bytes, hipMemcpyHostToDevice),
                          hipSuccess);
                void* in_ptr  = gpu_in.data();
                void* out_ptr = gpu_out.data();
                ASSERT_EQ(rocfft_execute(plan, &in_ptr, &out_ptr, nullptr), rocfft_status_success);

                host_out.resize(length);
                ASSERT_EQ(hipMemcpy(host_out.data(), gpu_out.data(), bytes, hipMemcpyDeviceToHost),
                          hipSuccess);
            };

            std::vector<std::complex<float>> ref;
            std::vector<std::complex<float>> out;
            ASSERT_NO_FATAL_FAILURE(run(false, ref));
            ASSERT_NO_FATAL_FAILURE(run(true, out));

            // callbacks scale the result by 2 * 3
            double max_ref  = 0.0;
            double max_diff = 0.0;
            for(size_t i = 0; i < length; ++i)
            {
                max_ref = std::max(max_ref, static_cast<double>(std::abs(ref[i] * 6.0f)));
                max_diff
                    = std::max(max_diff, static_cast<double>(std::abs(out[i] - ref[i] * 6.0f)));
            }
            EXPECT_LE(max_diff,
                      type_epsilon(fft_precision_single) * max_ref * std::log2(double(length)));
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// Symbol names for JIT callbacks are limited to 1024 bytes.  Names
// longer than that are rejected by the APIs that set the callbacks.
TEST(callback_jit, symbol_name_length_limit)
{
    PROB_SKIP_UNITTEST();
    if(callback_prob_factor == 0)
        GTEST_SKIP() << "callback tests are disabled";

    // must match the limit enforced by
    // rocfft_plan_description_set_load_callback and
    // rocfft_plan_description_set_store_callback
    static constexpr size_t symbol_name_max_bytes = 1024;

    try
    {
        // Compile a module so that we have valid bitcode to register
        // with the callbacks.  The symbol name is only matched against
        // the module contents at plan creation time.
        const auto code = compile_jit_callback(load_store_same_module_jit);

        const std::string name_at_limit(symbol_name_max_bytes, 'a');
        const std::string name_over_limit(symbol_name_max_bytes + 1, 'a');

        rocfft_plan_description_wrapper_t desc;
        ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);

        // symbol names at the limit are accepted
        ASSERT_EQ(rocfft_plan_description_set_load_callback(
                      desc, name_at_limit.c_str(), code.data(), code.size(), 0),
                  rocfft_status_success);
        ASSERT_EQ(rocfft_plan_description_set_store_callback(
                      desc, name_at_limit.c_str(), code.data(), code.size(), 0),
                  rocfft_status_success);

        // symbol names longer than the limit are rejected
        ASSERT_EQ(rocfft_plan_description_set_load_callback(
                      desc, name_over_limit.c_str(), code.data(), code.size(), 0),
                  rocfft_status_invalid_arg_value);
        ASSERT_EQ(rocfft_plan_description_set_store_callback(
                      desc, name_over_limit.c_str(), code.data(), code.size(), 0),
                  rocfft_status_invalid_arg_value);

        // A symbol name at the limit can still be used for a plan, as
        // long as it matches a symbol defined in the bitcode.
        const std::string long_symbol(symbol_name_max_bytes, 'l');
        const std::string long_symbol_module
            = std::string(R"(
extern "C"
__device__ float2 )")
              + long_symbol + R"((float2* input, size_t offset, void* cbdata, void* sharedMem)
{
    return input[offset];
}
)";
        const auto long_code = compile_jit_callback(long_symbol_module);

        rocfft_plan_description_wrapper_t desc_long;
        ASSERT_EQ(desc_long.alloc_with_err(), rocfft_status_success);
        ASSERT_EQ(rocfft_plan_description_set_load_callback(
                      desc_long, long_symbol.c_str(), long_code.data(), long_code.size(), 0),
                  rocfft_status_success);

        const size_t          length = 64;
        rocfft_plan_wrapper_t plan;
        ASSERT_EQ(plan.alloc_with_err(rocfft_placement_notinplace,
                                      rocfft_transform_type_complex_forward,
                                      rocfft_precision_single,
                                      1,
                                      &length,
                                      1,
                                      desc_long.get_raw()),
                  rocfft_status_success);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}
