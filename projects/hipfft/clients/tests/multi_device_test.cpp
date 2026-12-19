// Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "../../shared/accuracy_test.h"
#include "../../shared/fft_enums.h"
#include "../../shared/params_gen.h"
#include "../hipfft_params.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <numeric>
#include <optional>
#include <random>

extern fft_params::fft_mp_lib mp_lib;
extern int                    mp_ranks;

static const std::vector<std::vector<size_t>> multi_gpu_sizes = {
    {128, 256},
    {192, 768},
    {64, 128, 256},
    {96, 160, 192},
};

static const std::vector<size_t>        multi_gpu_batch_range = {4, 1};
static std::vector<std::vector<size_t>> ioffset_range_zero    = {{0, 0}};
static std::vector<std::vector<size_t>> ooffset_range_zero    = {{0, 0}};

enum SplitType
{
    // split both input and output on slow FFT dimension
    SLOW_INOUT,
    // split only input on slow FFT dimension, output is not split
    SLOW_IN,
    // split only output on slow FFT dimension, input is not split
    SLOW_OUT,
    // split input on slow FFT dimension, and output on fast FFT dimension
    SLOW_IN_FAST_OUT,
    // 3D pencil decomposition - one dimension is contiguous on input
    // and another dimension contiguous on output, remaining dims are
    // both split
    PENCIL_3D,
};

std::vector<fft_params> param_generator_multi_gpu(const std::optional<SplitType> type,
                                                  fft_auto_allocation            auto_alloc_setting
                                                  = fft_auto_allocation_default)
{
    if(mp_lib == fft_params::fft_mp_lib_none && mp_ranks != 1)
        throw std::runtime_error("Unexpected value of mp_ranks (" + std::to_string(mp_ranks)
                                 + ") without a multi-process library.");

    // need more than one device overall, of course
    const auto total_num_devices = mp_ranks * gpus_per_rank;
    if(total_num_devices < 2)
        return {};

    // We must either have an explicit split type or use
    // library-defined splitting (exclusive OR)
    if((type && mp_lib == fft_params::fft_mp_lib_none)
       || (!type && mp_lib == fft_params::fft_mp_lib_mpi))
    {
        return {};
    }

    static const std::vector<std::vector<size_t>> stride_range = {{1}};

    // function pointer callbacks need -fgpu-rdc, but that causes build
    // nondeterminism in kpack.
    // JIT callbacks are not yet supported on multi-GPU transforms
    auto multi_device_callbacks
        = {fft_callback_type_none, /*fft_callback_type_funcptr, fft_callback_type_jit*/};

    // gather cases to test as single-device params, then distribute
    // to multiple GPUs
    auto params_single = param_generator(test_prob,
                                         multi_gpu_sizes,
                                         precision_range_sp_dp,
                                         multi_gpu_batch_range,
                                         stride_generator(stride_range),
                                         stride_generator(stride_range),
                                         ioffset_range_zero,
                                         ooffset_range_zero,
                                         place_range,
                                         false,
                                         multi_device_callbacks,
                                         auto_alloc_setting);

    std::vector<fft_params> all_params;

    auto distribute_params = [=, &all_params](const std::vector<fft_params>& params) {
        for(auto& p : params)
        {
            // test library splitting
            if(!type)
            {
                // for single-batch, cuFFT only allows in-place
                if(p.nbatch == 1 && p.placement == fft_placement_notinplace)
                    continue;

                // Xt layouts as (input, output) split dimensions: batched transforms split
                // batches; unbatched ones go from INPLACE (split 1) to INPLACE_SHUFFLED (split 2)
                // or the other way, except that 2D real ones can't split the real domain's
                // innermost dimension
                // (dimension 0 is implicitly the batch dimension, followed by the lengths)
                std::vector<std::pair<size_t, size_t>> io_split_dims;
                if(p.nbatch > 1)
                    io_split_dims = {{0, 0}};
                else
                {
                    const bool is_2d_real = p.is_real() && p.length.size() == 2;
                    if(!is_2d_real || p.is_forward())
                        io_split_dims.emplace_back(1, 2);
                    if(!is_2d_real || p.is_inverse())
                        io_split_dims.emplace_back(2, 1);
                }

                for(const auto& [isplit, osplit] : io_split_dims)
                {
                    // distinct devices in random order, seeded per case so the draw doesn't
                    // depend on which other cases are generated
                    std::seed_seq    seed{random_seed, std::hash<std::string>{}(p.token()), isplit};
                    std::mt19937     prng(seed);
                    std::vector<int> devices(gpus_per_rank);
                    std::iota(devices.begin(), devices.end(), 0);
                    std::shuffle(devices.begin(), devices.end(), prng);
                    // batched transforms use at most one device per batch
                    if(p.nbatch > 1 && p.nbatch < gpus_per_rank)
                        devices.resize(p.nbatch);

                    auto param_multi = p;
                    param_multi.set_slab_field<fft_io::fft_io_in>(isplit, devices);
                    param_multi.set_slab_field<fft_io::fft_io_out>(osplit, devices);
                    all_params.emplace_back(std::move(param_multi));
                }
            }
            else
            {
                // the API only allows for batch-1 multi-process FFTs
                if(p.nbatch > 1)
                    continue;

                // user-specified split
                int brickCount = mp_ranks;

                // start with all-ones in grids
                std::vector<unsigned int> input_grid(p.length.size() + 1, 1);
                std::vector<unsigned int> output_grid(p.length.size() + 1, 1);

                auto p_dist = p;
                switch(*type)
                {
                case SLOW_INOUT:
                    input_grid[1]  = brickCount;
                    output_grid[1] = brickCount;
                    break;
                case SLOW_IN:
                    // this type only specifies input field and no output
                    // field, but multi-process transforms require both
                    // fields.
                    if(mp_lib != fft_params::fft_mp_lib_none)
                        continue;
                    input_grid[1] = brickCount;
                    break;
                case SLOW_OUT:
                    // this type only specifies output field and no input
                    // field, but multi-process transforms require both
                    // fields.
                    if(mp_lib != fft_params::fft_mp_lib_none)
                        continue;
                    output_grid[1] = brickCount;
                    break;
                case SLOW_IN_FAST_OUT:
                    // requires at least rank-2 FFT
                    if(p.length.size() < 2)
                        continue;
                    input_grid[1]      = brickCount;
                    output_grid.back() = brickCount;
                    break;
                case PENCIL_3D:
                    // need at least 2 bricks per split dimension, or 4 devices.
                    // also needs to be a 3D problem.
                    if(brickCount < 4 || p.length.size() != 3)
                        continue;

                    // make fast dimension contiguous on input
                    input_grid[1] = static_cast<unsigned int>(sqrt(brickCount));
                    input_grid[2] = brickCount / input_grid[1];
                    // make middle dimension contiguous on output
                    output_grid[1] = input_grid[1];
                    output_grid[3] = input_grid[2];
                    break;
                }

                p_dist.mp_lib = mp_lib;
                p_dist.distribute_field<fft_io::fft_io_in>(gpus_per_rank, input_grid, mp_ranks);
                p_dist.distribute_field<fft_io::fft_io_out>(gpus_per_rank, output_grid, mp_ranks);

                // "placement" flag is meaningless if exactly one of
                // input+output is a field.  So just add those cases if
                // the flag is "out-of-place", since "in-place" is
                // exactly the same test case.
                if(p_dist.placement == fft_placement_inplace
                   && p_dist.ifields.empty() != p_dist.ofields.empty())
                    continue;

                // in-place transforms require identical input/output layouts
                if(p.placement == fft_placement_inplace && input_grid != output_grid)
                    continue;
                all_params.push_back(std::move(p_dist));
            }
        }
    };

    distribute_params(params_single);

    return all_params;
}

// split both input and output on slowest FFT dim
INSTANTIATE_TEST_SUITE_P(multi_gpu_slowest_dim,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(SLOW_INOUT)),
                         accuracy_test::TestName);

// split slowest FFT dim only on input, or only on output
INSTANTIATE_TEST_SUITE_P(multi_gpu_slowest_input_dim,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(SLOW_IN)),
                         accuracy_test::TestName);
INSTANTIATE_TEST_SUITE_P(multi_gpu_slowest_output_dim,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(SLOW_OUT)),
                         accuracy_test::TestName);

// split input on slowest FFT and output on fastest, to minimize data
// movement (only makes sense for rank-2 and higher FFTs)
INSTANTIATE_TEST_SUITE_P(multi_gpu_slowin_fastout,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(SLOW_IN_FAST_OUT)),
                         accuracy_test::TestName);

// 3D pencil decompositions
INSTANTIATE_TEST_SUITE_P(multi_gpu_3d_pencils,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(PENCIL_3D)),
                         accuracy_test::TestName);

// library-decided splits
INSTANTIATE_TEST_SUITE_P(multi_gpu,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu({})),
                         accuracy_test::TestName);
// library-decided splits, with auto-allocation disabled.
INSTANTIATE_TEST_SUITE_P(various_multi_gpu,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu({},
                                                                       fft_auto_allocation_off)),
                         accuracy_test::TestName);

// Legacy "_multigpu_N" tokens, e.g., from older logs or bug reports, must still reproduce their
// cases: they parse into the fields and Xt sub-format hipFFT used for them, on devices 0 to N-1.
TEST(legacy_multigpu_token, parses_into_fields)
{
    for(const auto& [legacy_token, iformat] :
        std::vector<std::pair<std::string, hipfftXtSubFormat>>{
            {"complex_forward_len_128_256_single_ip_batch_4_istride_256_1_CI_ostride_256_1_CI_"
             "idist_32768_odist_32768_ioffset_0_0_ooffset_0_0_multigpu_2",
             HIPFFT_XT_FORMAT_INPLACE},
            {"real_forward_len_192_768_double_op_batch_3_istride_768_1_R_ostride_385_1_HI_idist_"
             "147456_odist_73920_ioffset_0_0_ooffset_0_0_multigpu_4",
             HIPFFT_XT_FORMAT_INPUT},
            {"complex_forward_len_64_128_256_single_ip_batch_1_istride_32768_256_1_CI_ostride_"
             "32768_256_1_CI_idist_2097152_odist_2097152_ioffset_0_0_ooffset_0_0_multigpu_2",
             HIPFFT_XT_FORMAT_INPLACE},
            {"real_inverse_len_96_160_192_single_ip_batch_1_istride_15520_97_1_HI_ostride_31040_"
             "194_1_R_idist_1489920_odist_2979840_ioffset_0_0_ooffset_0_0_multigpu_4",
             HIPFFT_XT_FORMAT_INPLACE_SHUFFLED}})
    {
        SCOPED_TRACE(legacy_token);
        fft_params parsed;
        ASSERT_NO_THROW(parsed.from_token(legacy_token));

        const auto token = parsed.token();
        EXPECT_EQ(token.find("_multigpu_"), std::string::npos) << token;
        EXPECT_NE(token.find("_ifield_"), std::string::npos) << token;
        EXPECT_NE(token.find("_ofield_"), std::string::npos) << token;

        hipfft_params params(parsed);
        EXPECT_NO_THROW(params.validate());
        EXPECT_EQ(params.xt_subformat(fft_io::fft_io_in), iformat);
    }
}
