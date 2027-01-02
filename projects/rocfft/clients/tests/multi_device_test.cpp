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

// RCCL coverage: when built with ROCFFT_RCCL_ENABLE, this multi-device suite
// drives the RCCL paths (InitRCCLCommunicator, CommRCCLGrouped/AllToAll). CI
// runs it against both the normal and RCCL builds, so these cases cover the
// RCCL interface without a separate standalone unit test. Running any case
// under --gtest_repeat also exercises cached-communicator reuse across
// sequential plans.
//
// Multi-process: ROCFFT_MPI_ENABLE is independent of ROCFFT_RCCL_ENABLE.
// Build with ROCFFT_MPI_ENABLE alone and run with --mp_lib mpi for the MPI
// paths (all-to-all, or point-to-point when a rank's bricks span more than
// one device). A build with both ROCFFT_MPI_ENABLE and ROCFFT_RCCL_ENABLE
// uses RCCL for the transpose only when every rank's bricks use one device;
// multi-device-per-rank plans still use MPI point-to-point.

#include "../../shared/accuracy_test.h"
#include "../../shared/fft_enums.h"
#include "../../shared/params_gen.h"
#include "../../shared/rocfft_params.h"
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

extern size_t                 random_seed;
extern fft_params::fft_mp_lib mp_lib;
extern int                    mp_ranks;

static const std::vector<std::vector<size_t>> multi_gpu_sizes = {
    {256},
    {256, 256},
    {256, 1},
    {1, 256},
    {256, 225},
    {256, 256, 225},
    {256, 256, 256},
    {320, 320, 320},
    {256, 256, 1},
    {256, 1, 256},
    {1, 256, 256},
    {256, 1, 1},
    {1, 1, 256},
    {1, 256, 1},
};
static constexpr size_t                 min_non_unit_batch = 4;
static std::vector<std::vector<size_t>> ioffset_range_zero = {{0, 0}};
static std::vector<std::vector<size_t>> ooffset_range_zero = {{0, 0}};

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
    // split I/O as (single-process) hipfft would implicitly do for the
    // considered number of devices
    IMPLICIT_HIPFFT,
    // different I/O devices but no decomposition
    DIFFERENT_IO_DEVICES,
    // split only the batch dimension, each output brick on the same device as the input
    // brick of same batch range, listed in a shuffled order (out-of-place only)
    BATCH_COLOCATED,
    // split only the batch dimension, each output brick on a different device than the
    // input brick of same batch range (out-of-place only)
    BATCH_RELOCATED
};

std::vector<fft_params> param_generator_multi_gpu(const SplitType type)
{
    if(mp_lib == fft_params::fft_mp_lib_none && mp_ranks != 1)
        throw std::runtime_error("Unexpected value of mp_ranks (" + std::to_string(mp_ranks)
                                 + ") without a multi-process library.");

    // need more than one device overall, of course
    const auto total_num_devices = mp_ranks * gpus_per_rank;
    if(total_num_devices < 2)
        return {};

    static const std::vector<std::vector<size_t>> stride_range = {{1}};

    std::vector<size_t> batch_range = {min_non_unit_batch, 1};
    if(mp_lib == fft_params::fft_mp_lib_mpi)
    {
        // with MPI, batch splits need a brick per rank, otherwise
        // tests aren't generated and coverage is sacrificed
        if(type == BATCH_COLOCATED || type == BATCH_RELOCATED)
            batch_range = {std::max(min_non_unit_batch, total_num_devices)};
        else if(type == IMPLICIT_HIPFFT && total_num_devices > min_non_unit_batch)
            batch_range[0] = total_num_devices;
    }

    // gather cases to test as single-device params, then distribute
    // to multiple GPUs
    std::vector<fft_params> params_single = param_generator_base(
        test_prob,
        trans_type_range_full,
        multi_gpu_sizes,
        precision_range_sp_dp,
        batch_range,
        generate_types,
        stride_generator(stride_range),
        stride_generator(stride_range),
        ioffset_range_zero,
        ooffset_range_zero,
        place_range,
        false,
        // function pointer callbacks are not supported for multi-GPU
        {fft_callback_type_none, fft_callback_type_jit /*, fft_callback_type_funcptr*/});

    std::vector<fft_params> all_params;

    auto distribute_params = [=, &all_params](const std::vector<fft_params>& params) {
        static std::ranlux24_base gen(random_seed);
        for(auto& p : params)
        {
            // start with all-ones in grids
            std::vector<unsigned int>          input_grid(p.length.size() + 1, 1);
            std::vector<unsigned int>          output_grid(p.length.size() + 1, 1);
            int                                start_global_dev_id_input  = 0;
            int                                start_global_dev_id_output = 0;
            std::uniform_int_distribution<int> dev_rng(0, total_num_devices - 1);

            auto p_dist = p;
            switch(type)
            {
            case SLOW_INOUT:
                input_grid[1]  = total_num_devices;
                output_grid[1] = total_num_devices;
                break;
            case SLOW_IN:
                // this type only specifies input field and no output
                // field, but multi-process transforms require both
                // fields.
                if(mp_ranks > 1)
                    continue;
                if(p_dist.placement == fft_placement_inplace)
                    continue;
                input_grid[1] = total_num_devices;
                break;
            case SLOW_OUT:
                // this type only specifies output field and no input
                // field, but multi-process transforms require both
                // fields.
                if(mp_ranks > 1)
                    continue;
                if(p_dist.placement == fft_placement_inplace)
                    continue;
                output_grid[1] = total_num_devices;
                break;
            case SLOW_IN_FAST_OUT:
                // requires at least rank-2 FFT
                if(p.length.size() < 2)
                    continue;
                input_grid[1]      = total_num_devices;
                output_grid.back() = total_num_devices;
                break;
            case PENCIL_3D:
                // need at least 2 bricks per split dimension, or 4 devices.
                // also needs to be a 3D problem.
                if(total_num_devices < 4 || p.length.size() != 3)
                    continue;

                // make fast dimension contiguous on input
                input_grid[1] = static_cast<unsigned int>(sqrt(total_num_devices));
                input_grid[2] = total_num_devices / input_grid[1];
                // make middle dimension contiguous on output
                output_grid[1] = input_grid[1];
                output_grid[3] = input_grid[2];
                break;
            case IMPLICIT_HIPFFT:
                // unbatched 1D cases are irrelevant at the moment
                if(p.length.size() < 2 && p.nbatch <= 1)
                    continue;
                if(p.nbatch > 1)
                {
                    // only the batch dimension is split
                    input_grid[0] = output_grid[0]
                        = std::min(p.nbatch, static_cast<size_t>(total_num_devices));
                }
                else
                {
                    // Slowest nonbatch dimension is split on input (resp. output)
                    // of forward (resp. inverse) transforms. Second-slowest nonbatch
                    // dimension is split on output (resp. input) of forward (resp.
                    // inverse) transforms
                    if(p.is_forward())
                    {
                        input_grid[1]  = total_num_devices;
                        output_grid[2] = total_num_devices;
                    }
                    else
                    {
                        input_grid[2]  = total_num_devices;
                        output_grid[1] = total_num_devices;
                    }
                }
                break;
            case DIFFERENT_IO_DEVICES:
                if(mp_lib != fft_params::fft_mp_lib_none)
                    continue; // FIXME, fails even with only 2 ranks
                if(p.placement == fft_placement_inplace)
                    continue; // only out-of-place
                start_global_dev_id_input  = dev_rng(gen);
                start_global_dev_id_output = dev_rng(gen);
                while(start_global_dev_id_input == start_global_dev_id_output)
                    start_global_dev_id_output = dev_rng(gen);
                break;
            case BATCH_COLOCATED:
                // in-place already covered by IMPLICIT_HIPFFT
                if(p.nbatch < 2 || p.placement == fft_placement_inplace)
                    continue;
                input_grid[0] = output_grid[0]
                    = std::min(p.nbatch, static_cast<size_t>(total_num_devices));
                break;
            case BATCH_RELOCATED:
                if(p.nbatch < 2 || p.placement == fft_placement_inplace)
                    continue;
                input_grid[0] = output_grid[0]
                    = std::min(p.nbatch, static_cast<size_t>(total_num_devices));
                start_global_dev_id_output = 1;
                break;
            default:
                throw std::invalid_argument("param_generator_multi_gpu: unkonwn split type");
            }

            bool too_short_lengths = false;
            for(size_t dim = 0; !too_short_lengths && dim < p.length.size(); dim++)
                too_short_lengths
                    |= p.length[dim] < input_grid[dim + 1] || p.length[dim] < output_grid[dim + 1];
            if(too_short_lengths)
                continue;
            if(mp_lib == fft_params::fft_mp_lib_mpi && p_dist.is_real() && p.length.back() == 1)
                continue; // known issues to fix in mpi_worker.h

            p_dist.mp_lib = mp_lib;
            p_dist.distribute_field<fft_io::fft_io_in>(
                gpus_per_rank, input_grid, mp_ranks, start_global_dev_id_input);
            p_dist.distribute_field<fft_io::fft_io_out>(
                gpus_per_rank, output_grid, mp_ranks, start_global_dev_id_output);
            if(type == BATCH_COLOCATED)
                std::shuffle(p_dist.ofields[0].bricks.begin(), p_dist.ofields[0].bricks.end(), gen);

            if(mp_ranks > 1)
            {
                std::set<int> used_ranks;
                for(const auto& io_fields : {p_dist.ifields, p_dist.ofields})
                {
                    if(io_fields.empty())
                        used_ranks.insert(0); // implicit "current" rank
                    for(const auto& io_field : io_fields)
                    {
                        for(const auto& b : io_field.bricks)
                            used_ranks.insert(b.rank);
                    }
                }
                if(used_ranks.size() < static_cast<size_t>(mp_ranks))
                {
                    // some ranks have nothing to do...
                    continue;
                }
            }

            all_params.push_back(p_dist);
            // also test result scaling for multi-GPU plans
            p_dist.scale_factor = 4.23;
            all_params.push_back(std::move(p_dist));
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

// decompositions as hipFFT would define under the hood
INSTANTIATE_TEST_SUITE_P(multi_gpu_implicit_hipfft,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(IMPLICIT_HIPFFT)),
                         accuracy_test::TestName);

// input data on one device, output data on another
INSTANTIATE_TEST_SUITE_P(multi_gpu_different_io_devices,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(DIFFERENT_IO_DEVICES)),
                         accuracy_test::TestName);

// embarrassingly-parallel transforms: batch-only split, shuffled output bricks
INSTANTIATE_TEST_SUITE_P(multi_gpu_batch_colocated,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(BATCH_COLOCATED)),
                         accuracy_test::TestName);

// batch-only split that cannot be paired brickwise, requiring data movement
INSTANTIATE_TEST_SUITE_P(multi_gpu_batch_relocated,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu(BATCH_RELOCATED)),
                         accuracy_test::TestName);

TEST(multi_gpu_validate, catch_validation_errors)
{
    if(hash_prob(random_seed, ::testing::UnitTest::GetInstance()->current_test_info()->name())
       > test_prob)
    {
        GTEST_SKIP();
    }

    const auto all_split_types = {SLOW_INOUT,
                                  SLOW_IN,
                                  SLOW_OUT,
                                  SLOW_IN_FAST_OUT,
                                  PENCIL_3D,
                                  IMPLICIT_HIPFFT,
                                  BATCH_COLOCATED};

    for(auto type : all_split_types)
    {
        // gather all of the multi-GPU test cases
        auto params = param_generator_multi_gpu(type);

        for(size_t i = 0; i < params.size(); ++i)
        {
            auto& param = params[i];

            // We're only validating split types and these tests
            // won't specify callbacks
            if(param.run_callbacks != fft_callback_type_none)
                continue;

            // this validation runs in rocfft-test itself and
            // multi-process libs are not initialized.
            if(param.mp_lib != fft_params::fft_mp_lib_none)
                continue;

            std::vector<fft_params::fft_field*> available_fields;
            if(!param.ifields.empty())
                available_fields.push_back(&param.ifields.front());
            if(!param.ofields.empty())
                available_fields.push_back(&param.ofields.front());

            // get iterator to the brick we will modify
            auto field      = available_fields[i % available_fields.size()];
            auto brick_iter = field->bricks.begin() + i % field->bricks.size();

            // iterate through the 5 cases we want to test:
            switch(i % 5)
            {
            case 0:
            {
                // missing brick
                field->bricks.erase(brick_iter);
                break;
            }
            case 1:
            {
                // a brick's lower index too small by one
                size_t& index = brick_iter->lower[i % brick_iter->lower.size()];
                // don't worry about underflow since that should also
                // produce an invalid brick layout
                --index;
                break;
            }
            case 2:
            {
                // a brick's lower index too large by one
                size_t& index = brick_iter->lower[i % brick_iter->lower.size()];
                ++index;
                break;
            }
            case 3:
            {
                // a brick's upper index too small by one
                size_t& index = brick_iter->upper[i % brick_iter->lower.size()];
                // don't worry about underflow since that should also
                // produce an invalid brick layout
                --index;
                break;
            }
            case 4:
            {
                // a brick's upper index too large by one
                size_t& index = brick_iter->upper[i % brick_iter->lower.size()];
                ++index;
                break;
            }
            }

            rocfft_params rparam{param};
            // brick layout is invalid, so this should fail
            try
            {
                rparam.setup_structs();
            }
            catch(std::runtime_error&)
            {
                continue;
            }
            // didn't get an exception, fail the test
            GTEST_FAIL() << "invalid brick layout " << rparam.token()
                         << " should have failed, but plan was created successfully";
        }
    }
}

// Tokens are converted to the number of ranks of the run (see
// token_for_mp_ranks): add a multi-rank token only if (part of) the root
// cause of the issue it covers is exclusive to multi-process logic, and
// cover any other part with single-rank tokens.
static const auto multi_gpu_tokens = {
    // clang-format off

    // input bricks are not contiguous
    "real_forward_len_160_160_160_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_80_160_160_stride_0_25920_162_1_dev_0_brick_lower_0_80_0_0_upper_1_160_160_160_stride_0_25920_162_1_rank_1_dev_0_ofield_brick_lower_0_0_0_0_upper_1_160_80_81_stride_0_6480_81_1_dev_0_brick_lower_0_0_80_0_upper_1_160_160_81_stride_0_6480_81_1_rank_1_dev_0",
    // output bricks are not contiguous
    "real_forward_len_160_160_160_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_80_160_160_stride_0_25600_160_1_dev_0_brick_lower_0_80_0_0_upper_1_160_160_160_stride_0_25600_160_1_rank_1_dev_0_ofield_brick_lower_0_0_0_0_upper_1_160_80_81_stride_0_6560_82_1_dev_0_brick_lower_0_0_80_0_upper_1_160_160_81_stride_0_6560_82_1_rank_1_dev_0",
    // neither input nor output bricks are contiguous
    "real_forward_len_160_160_160_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_80_160_160_stride_0_25920_162_1_dev_0_brick_lower_0_80_0_0_upper_1_160_160_160_stride_0_25920_162_1_rank_1_dev_0_ofield_brick_lower_0_0_0_0_upper_1_160_80_81_stride_0_6560_82_1_dev_0_brick_lower_0_0_80_0_upper_1_160_160_81_stride_0_6560_82_1_rank_1_dev_0",
    // slab-decomposed c2c with padded input strides
    "complex_forward_len_128_256_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_64_256_stride_262144_4096_1_dev_0_brick_lower_0_64_0_upper_1_128_256_stride_262144_4096_1_dev_1_ofield_brick_lower_0_0_0_upper_1_128_128_stride_16384_128_1_dev_0_brick_lower_0_0_128_upper_1_128_256_stride_16384_128_1_dev_1",
    // pencil-decomposed c2c with padded input distances
    "complex_forward_len_8_8_8_single_op_batch_64_ifield_brick_lower_0_0_0_0_upper_64_4_4_8_stride_4096_32_8_1_dev_0_brick_lower_0_0_4_0_upper_64_4_8_8_stride_4096_32_8_1_dev_1_brick_lower_0_4_0_0_upper_64_8_4_8_stride_4096_32_8_1_dev_2_brick_lower_0_4_4_0_upper_64_8_8_8_stride_4096_32_8_1_dev_3_ofield_brick_lower_0_0_0_0_upper_64_4_8_4_stride_128_32_4_1_dev_0_brick_lower_0_0_0_4_upper_64_4_8_8_stride_128_32_4_1_dev_1_brick_lower_0_4_0_0_upper_64_8_8_4_stride_128_32_4_1_dev_2_brick_lower_0_4_0_4_upper_64_8_8_8_stride_128_32_4_1_dev_3",
    // 1D multi-process batched in-place transform using 1 device per rank
    "complex_forward_len_256_double_ip_batch_4_ifield_brick_lower_0_0_upper_4_128_stride_128_1_dev_0_brick_lower_0_128_upper_4_256_stride_128_1_rank_1_dev_0_ofield_brick_lower_0_0_upper_4_128_stride_128_1_dev_0_brick_lower_0_128_upper_4_256_stride_128_1_rank_1_dev_0",
    // 2D multi-process out-of-place transform using 2 MPI ranks each with 2 GPUs
    "complex_forward_len_128_256_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_128_64_stride_8192_64_1_dev_0_brick_lower_0_0_64_upper_1_128_128_stride_8192_64_1_rank_1_dev_0_brick_lower_0_0_128_upper_1_128_192_stride_8192_64_1_rank_0_dev_1_brick_lower_0_0_192_upper_1_128_256_stride_8192_64_1_rank_1_dev_1_ofield_brick_lower_0_0_0_upper_1_128_64_stride_8192_64_1_dev_0_brick_lower_0_0_64_upper_1_128_128_stride_8192_64_1_rank_1_dev_0_brick_lower_0_0_128_upper_1_128_192_stride_8192_64_1_rank_0_dev_1_brick_lower_0_0_192_upper_1_128_256_stride_8192_64_1_rank_1_dev_1",
    // 3D multi-process out-of-place transform using 2 MPI ranks each with 2 GPUs
    "complex_forward_len_256_256_256_double_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_64_256_256_stride_4194304_65536_256_1_dev_0_brick_lower_0_64_0_0_upper_1_128_256_256_stride_4194304_65536_256_1_rank_0_dev_1_brick_lower_0_128_0_0_upper_1_192_256_256_stride_4194304_65536_256_1_rank_1_dev_0_brick_lower_0_192_0_0_upper_1_256_256_256_stride_4194304_65536_256_1_rank_1_dev_1_ofield_brick_lower_0_0_0_0_upper_1_256_256_64_stride_4194304_16384_64_1_dev_0_brick_lower_0_0_0_64_upper_1_256_256_128_stride_4194304_16384_64_1_rank_0_dev_1_brick_lower_0_0_0_128_upper_1_256_256_192_stride_4194304_16384_64_1_rank_1_dev_0_brick_lower_0_0_0_192_upper_1_256_256_256_stride_4194304_16384_64_1_rank_1_dev_1",
    // 3D multi-process batched in-place transform using 2 MPI ranks each with 2 GPUs
    "complex_forward_len_128_300_256_single_op_batch_4_ifield_brick_lower_0_0_0_0_upper_4_32_300_256_stride_2457600_76800_256_1_dev_0_brick_lower_0_32_0_0_upper_4_64_300_256_stride_2457600_76800_256_1_rank_1_dev_0_brick_lower_0_64_0_0_upper_4_96_300_256_stride_2457600_76800_256_1_rank_0_dev_1_brick_lower_0_96_0_0_upper_4_128_300_256_stride_2457600_76800_256_1_rank_1_dev_1_ofield_brick_lower_0_0_0_0_upper_4_128_300_64_stride_2457600_19200_64_1_dev_0_brick_lower_0_0_0_64_upper_4_128_300_128_stride_2457600_19200_64_1_rank_1_dev_0_brick_lower_0_0_0_128_upper_4_128_300_192_stride_2457600_19200_64_1_rank_0_dev_1_brick_lower_0_0_0_192_upper_4_128_300_256_stride_2457600_19200_64_1_rank_1_dev_1",

    // 2D, 2-device out-of-place transform where both devices require work memory
    "complex_forward_len_8_65536_8_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_8_32768_8_stride_2097152_262144_8_1_dev_0_brick_lower_0_0_32768_0_upper_1_8_65536_8_stride_2097152_262144_8_1_dev_1_ofield_brick_lower_0_0_0_0_upper_1_8_65536_4_stride_2097152_262144_4_1_dev_0_brick_lower_0_0_0_4_upper_1_8_65536_8_stride_2097152_262144_4_1_dev_1",
    // 3D 8-device decomposition with an unbalanceable slow-dim pencil factorization
    // exercises the BuildOptMultiDevicePlan exception-safety fallback
    "complex_forward_len_8_2_2_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_2_1_2_stride_4_2_2_1_dev_0_brick_lower_0_0_1_0_upper_1_2_2_2_stride_4_2_2_1_dev_1_brick_lower_0_2_0_0_upper_1_4_1_2_stride_4_2_2_1_dev_2_brick_lower_0_2_1_0_upper_1_4_2_2_stride_4_2_2_1_dev_3_brick_lower_0_4_0_0_upper_1_6_1_2_stride_4_2_2_1_dev_4_brick_lower_0_4_1_0_upper_1_6_2_2_stride_4_2_2_1_dev_5_brick_lower_0_6_0_0_upper_1_8_1_2_stride_4_2_2_1_dev_6_brick_lower_0_6_1_0_upper_1_8_2_2_stride_4_2_2_1_dev_7_ofield_brick_lower_0_0_0_0_upper_1_8_1_1_stride_8_1_1_1_dev_0_brick_lower_0_0_0_1_upper_1_8_1_2_stride_8_1_1_1_dev_1_brick_lower_0_0_1_0_upper_1_8_2_1_stride_8_1_1_1_dev_2_brick_lower_0_0_1_1_upper_1_8_2_2_stride_8_1_1_1_dev_3",
    // 3D pencil-to-slab
    "complex_forward_len_8_8_8_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_4_4_8_stride_128_32_8_1_dev_0_brick_lower_0_0_4_0_upper_1_4_8_8_stride_128_32_8_1_dev_1_brick_lower_0_4_0_0_upper_1_8_4_8_stride_128_32_8_1_dev_2_brick_lower_0_4_4_0_upper_1_8_8_8_stride_128_32_8_1_dev_3_ofield_brick_lower_0_0_0_0_upper_1_2_8_8_stride_128_64_8_1_dev_0_brick_lower_0_2_0_0_upper_1_4_8_8_stride_128_64_8_1_dev_1_brick_lower_0_4_0_0_upper_1_6_8_8_stride_128_64_8_1_dev_2_brick_lower_0_6_0_0_upper_1_8_8_8_stride_128_64_8_1_dev_3",
    // same, with JIT load/store callbacks
    "complex_forward_len_8_8_8_single_op_batch_1_ifield_brick_lower_0_0_0_0_upper_1_4_4_8_stride_128_32_8_1_dev_0_brick_lower_0_0_4_0_upper_1_4_8_8_stride_128_32_8_1_dev_1_brick_lower_0_4_0_0_upper_1_8_4_8_stride_128_32_8_1_dev_2_brick_lower_0_4_4_0_upper_1_8_8_8_stride_128_32_8_1_dev_3_ofield_brick_lower_0_0_0_0_upper_1_2_8_8_stride_128_64_8_1_dev_0_brick_lower_0_2_0_0_upper_1_4_8_8_stride_128_64_8_1_dev_1_brick_lower_0_4_0_0_upper_1_6_8_8_stride_128_64_8_1_dev_2_brick_lower_0_6_0_0_upper_1_8_8_8_stride_128_64_8_1_dev_3_JITCB",
    // lone input and output bricks on the same, non-current device
    "complex_forward_len_256_double_ip_batch_4_ifield_brick_lower_0_0_upper_4_256_stride_256_1_dev_1_ofield_brick_lower_0_0_upper_4_256_stride_256_1_dev_1",
    "real_forward_len_256_256_single_op_batch_2_ifield_brick_lower_0_0_0_upper_2_256_256_stride_65536_256_1_dev_1_ofield_brick_lower_0_0_0_upper_2_256_129_stride_33024_129_1_dev_1_JITCB",
    "real_inverse_len_256_double_op_batch_4_ifield_brick_lower_0_0_upper_4_129_stride_129_1_dev_1_ofield_brick_lower_0_0_upper_4_256_stride_256_1_dev_1",
    // same, with a Bluestein length requiring work memory
    "complex_forward_len_10007_single_op_batch_2_ifield_brick_lower_0_0_upper_2_10007_stride_10007_1_dev_1_ofield_brick_lower_0_0_upper_2_10007_stride_10007_1_dev_1",
    // 2D, both input bricks on device 0 needing work memory, output split over 2 devices
    "complex_forward_len_8_16384_double_op_batch_1_ifield_brick_lower_0_0_0_upper_1_4_16384_stride_65536_16384_1_dev_0_brick_lower_0_4_0_upper_1_8_16384_stride_65536_16384_1_dev_0_ofield_brick_lower_0_0_0_upper_1_8_8192_stride_65536_8192_1_dev_0_brick_lower_0_0_8192_upper_1_8_16384_stride_65536_8192_1_dev_1",
    // same, with padded input strides
    "complex_forward_len_8_16384_double_op_batch_1_ifield_brick_lower_0_0_0_upper_1_4_16384_stride_65544_16386_1_dev_0_brick_lower_0_4_0_upper_1_8_16384_stride_65544_16386_1_dev_0_ofield_brick_lower_0_0_0_upper_1_8_8192_stride_65536_8192_1_dev_0_brick_lower_0_0_8192_upper_1_8_16384_stride_65536_8192_1_dev_1",
    // multi-process with a rank owning output bricks only: lone input brick on rank 0
    // (device 0 on every rank, so that MPI runs with a single device per rank include them)
    "complex_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_64_128_stride_8192_128_1_dev_0_ofield_brick_lower_0_0_0_upper_1_32_128_stride_4096_128_1_dev_0_brick_lower_0_32_0_upper_1_64_128_stride_4096_128_1_rank_1_dev_0",
    // multi-process with a rank owning input bricks only: lone output brick on rank 0
    "complex_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_64_64_stride_4096_64_1_dev_0_brick_lower_0_0_64_upper_1_64_128_stride_4096_64_1_rank_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_128_stride_8192_128_1_dev_0",
    "real_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_32_128_stride_4096_128_1_dev_0_brick_lower_0_32_0_upper_1_64_128_stride_4096_128_1_rank_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_65_stride_4160_65_1_dev_0",
    // several input and output bricks on the same device, redistributed between them
    "complex_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_32_128_stride_4096_128_1_dev_0_brick_lower_0_32_0_upper_1_64_128_stride_4096_128_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_64_stride_4096_64_1_dev_0_brick_lower_0_0_64_upper_1_64_128_stride_4096_64_1_dev_0",
    // multi-process with several bricks per rank on both sides, so ranks exchange several blocks
    "complex_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_16_128_stride_2048_128_1_dev_0_brick_lower_0_16_0_upper_1_32_128_stride_2048_128_1_dev_0_brick_lower_0_32_0_upper_1_48_128_stride_2048_128_1_rank_1_dev_0_brick_lower_0_48_0_upper_1_64_128_stride_2048_128_1_rank_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_32_stride_2048_32_1_dev_0_brick_lower_0_0_32_upper_1_64_64_stride_2048_32_1_dev_0_brick_lower_0_0_64_upper_1_64_96_stride_2048_32_1_rank_1_dev_0_brick_lower_0_0_96_upper_1_64_128_stride_2048_32_1_rank_1_dev_0",
    // same, with one output brick per rank
    "real_forward_len_64_128_single_op_batch_1_ifield_brick_lower_0_0_0_upper_1_16_128_stride_2048_128_1_dev_0_brick_lower_0_16_0_upper_1_32_128_stride_2048_128_1_dev_0_brick_lower_0_32_0_upper_1_48_128_stride_2048_128_1_rank_1_dev_0_brick_lower_0_48_0_upper_1_64_128_stride_2048_128_1_rank_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_33_stride_2112_33_1_dev_0_brick_lower_0_0_33_upper_1_64_65_stride_2048_32_1_rank_1_dev_0",
    // multi-process in-place with several bricks per device whose input and output sizes
    // differ, so a device's output bricks are not back to back in its buffer
    "complex_forward_len_64_128_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_24_128_stride_3072_128_1_dev_0_brick_lower_0_24_0_upper_1_32_128_stride_1024_128_1_dev_0_brick_lower_0_32_0_upper_1_56_128_stride_3072_128_1_rank_1_dev_0_brick_lower_0_56_0_upper_1_64_128_stride_1024_128_1_rank_1_dev_0_ofield_brick_lower_0_0_0_upper_1_64_32_stride_2048_32_1_dev_0_brick_lower_0_0_32_upper_1_64_64_stride_2048_32_1_dev_0_brick_lower_0_0_64_upper_1_64_96_stride_2048_32_1_rank_1_dev_0_brick_lower_0_0_96_upper_1_64_128_stride_2048_32_1_rank_1_dev_0",
    // same, with each rank also using a second device
    "complex_forward_len_96_192_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_24_192_stride_4608_192_1_dev_0_brick_lower_0_24_0_upper_1_32_192_stride_1536_192_1_dev_0_brick_lower_0_32_0_upper_1_48_192_stride_3072_192_1_dev_1_brick_lower_0_48_0_upper_1_72_192_stride_4608_192_1_rank_1_dev_0_brick_lower_0_72_0_upper_1_80_192_stride_1536_192_1_rank_1_dev_0_brick_lower_0_80_0_upper_1_96_192_stride_3072_192_1_rank_1_dev_1_ofield_brick_lower_0_0_0_upper_1_96_32_stride_3072_32_1_dev_0_brick_lower_0_0_32_upper_1_96_64_stride_3072_32_1_dev_0_brick_lower_0_0_64_upper_1_96_96_stride_3072_32_1_dev_1_brick_lower_0_0_96_upper_1_96_128_stride_3072_32_1_rank_1_dev_0_brick_lower_0_0_128_upper_1_96_160_stride_3072_32_1_rank_1_dev_0_brick_lower_0_0_160_upper_1_96_192_stride_3072_32_1_rank_1_dev_1",
    // in-place bricks sharing buffers (multi_gpu_invalid_tokens lists rejected ones):
    // whole to slabs
    "complex_forward_len_30_single_ip_batch_1_ifield_brick_lower_0_0_upper_1_30_stride_30_1_dev_0_ofield_brick_lower_0_0_upper_1_12_stride_12_1_dev_0_brick_lower_0_12_upper_1_30_stride_18_1_dev_0",
    // batched whole to slabs spaced like it
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_0_0_upper_4_12_stride_30_1_dev_0_brick_lower_0_12_upper_4_30_stride_30_1_dev_0",
    // batch chunks to whole
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_1_30_stride_30_1_dev_0_brick_lower_1_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_0_0_upper_4_30_stride_30_1_dev_0",
    // batch chunks to reversed batch chunks
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_1_30_stride_30_1_dev_0_brick_lower_1_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_1_0_upper_4_30_stride_30_1_dev_0_brick_lower_0_0_upper_1_30_stride_30_1_dev_0",
    // slabs to reversed slabs
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_4_12_stride_12_1_dev_0_brick_lower_0_12_upper_4_30_stride_18_1_dev_0_ofield_brick_lower_0_12_upper_4_30_stride_18_1_dev_0_brick_lower_0_0_upper_4_12_stride_12_1_dev_0",
    // real chunks to Hermitian whole
    "real_forward_len_8_single_ip_batch_2_ifield_brick_lower_0_0_upper_1_8_stride_10_1_dev_0_brick_lower_1_0_upper_2_8_stride_10_1_dev_0_ofield_brick_lower_0_0_upper_2_5_stride_5_1_dev_0",
    // padded real slabs, forward and inverse
    "real_forward_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_8_stride_30_10_1_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_30_10_1_dev_0_ofield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0",
    "real_inverse_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0_ofield_brick_lower_0_0_0_upper_1_3_8_stride_30_10_1_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_30_10_1_dev_0",
    // clang-format on
};

// Single-process multi-device distributions of 2D and 3D transforms with a
// Bluestein (prime 10007) length on the contiguous or a non-contiguous axis:
// one side is split on the slowest axis, the other on the fastest axis, the
// latter never being in the real domain.
static std::vector<std::string> multi_gpu_bluestein_tokens()
{
    std::vector<std::string> tokens;
    if(mp_lib != fft_params::fft_mp_lib_none || gpus_per_rank < 2)
        return tokens;

    const std::vector<std::vector<size_t>> lengths
        = {{16, 10007}, {10007, 16}, {10007, 16, 16}, {16, 10007, 16}, {16, 16, 10007}};
    for(const auto& length : lengths)
    {
        // split axes (indices in fields, i.e. batch first) on input and output
        for(const auto& [in_split, out_split] : {std::pair<size_t, size_t>{1, length.size()},
                                                 std::pair<size_t, size_t>{length.size(), 1}})
        {
            for(const auto transform_type : trans_type_range_full)
            {
                for(const auto placement : {fft_placement_notinplace, fft_placement_inplace})
                {
                    for(const size_t nbatch : {min_non_unit_batch, size_t{1}})
                    {
                        fft_params p;
                        p.length         = length;
                        p.precision      = fft_precision_single;
                        p.nbatch         = nbatch;
                        p.transform_type = transform_type;
                        p.placement      = placement;
                        p.validate();

                        // do not split the contiguous axis in the real domain
                        if(p.is_real() && (p.is_forward() ? in_split : out_split) == length.size())
                            continue;

                        // as many bricks as devices, but no empty brick
                        std::vector<unsigned int> in_grid(length.size() + 1, 1);
                        std::vector<unsigned int> out_grid(length.size() + 1, 1);
                        in_grid[in_split]   = std::min(gpus_per_rank, p.ilength()[in_split - 1]);
                        out_grid[out_split] = std::min(gpus_per_rank, p.olength()[out_split - 1]);
                        p.distribute_field<fft_io::fft_io_in>(gpus_per_rank, in_grid);
                        p.distribute_field<fft_io::fft_io_out>(gpus_per_rank, out_grid);
                        tokens.push_back(p.token());
                    }
                }
            }
        }
    }
    return tokens;
}

// Relocate a token's bricks if the run has one rank (mp_ranks) and the
// token several, or the reverse, with D devices per rank: device j of a
// single-rank token moves to device j % D of rank j / D, with D set to
// gpus_per_rank; the reverse conversion uses the smallest D that fits the
// token, i.e., its largest device ID plus one.
static std::string token_for_mp_ranks(const std::string& token)
{
    fft_params params;
    params.from_token(token);

    int max_rank      = 0;
    int max_device_id = 0;
    for(const auto* fields : {&params.ifields, &params.ofields})
        for(const auto& f : *fields)
            for(const auto& b : f.bricks)
            {
                max_rank      = std::max(max_rank, b.rank);
                max_device_id = std::max(max_device_id, b.device);
            }

    const bool to_multi_rank = mp_ranks > 1;
    if(to_multi_rank != (max_rank > 0))
    {
        const int devices_per_rank
            = to_multi_rank ? static_cast<int>(gpus_per_rank) : max_device_id + 1;
        for(auto* fields : {&params.ifields, &params.ofields})
            for(auto& f : *fields)
                for(auto& b : f.bricks)
                {
                    if(to_multi_rank)
                    {
                        b.rank   = b.device / devices_per_rank;
                        b.device = b.device % devices_per_rank;
                    }
                    else
                    {
                        b.device += b.rank * devices_per_rank;
                        b.rank = 0;
                    }
                }
    }
    return params.token();
}

std::vector<fft_params> param_generator_multi_gpu_adhoc()
{
    std::vector<std::string> tokens;
    for(const auto& token : multi_gpu_tokens)
    {
        auto converted = token_for_mp_ranks(token);
        if(std::find(tokens.begin(), tokens.end(), converted) == tokens.end())
            tokens.push_back(std::move(converted));
    }

    auto all_params = param_generator_token(test_prob, tokens);
    for(auto& p : param_generator_token(test_prob, multi_gpu_bluestein_tokens()))
        all_params.push_back(std::move(p));

    // check if fields use ranks or devices that aren't available
    auto unavailable_bricks = [=](const std::vector<fft_params::fft_field>& fields) {
        return std::any_of(fields.begin(), fields.end(), [=](const fft_params::fft_field& f) {
            return std::any_of(
                f.bricks.begin(), f.bricks.end(), [=](const fft_params::fft_brick& b) {
                    return b.device >= static_cast<int>(gpus_per_rank) || b.rank >= mp_ranks;
                });
        });
    };

    auto single_rank = [](const fft_params& params) {
        std::set<int> ranks;
        for(const auto* fields : {&params.ifields, &params.ofields})
            for(const auto& f : *fields)
                for(const auto& b : f.bricks)
                    ranks.insert(b.rank);
        return ranks.size() < 2;
    };

    all_params.erase(std::remove_if(all_params.begin(),
                                    all_params.end(),
                                    [=](const fft_params& params) {
                                        return unavailable_bricks(params.ifields)
                                               || unavailable_bricks(params.ofields)
                                               || (mp_ranks > 1 && single_rank(params));
                                    }),
                     all_params.end());

    // modify the remaining test cases to use the current multi-GPU lib
    for(auto& params : all_params)
        params.mp_lib = mp_lib;
    return all_params;
}

INSTANTIATE_TEST_SUITE_P(multi_gpu_adhoc_token,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_multi_gpu_adhoc()),
                         accuracy_test::TestName);

// A distributed Bluestein (prime 10007) plan must not silently fall back to
// running the whole transform on one device. Detect that fallback by checking
// every device's work buffer stays below the single-device size.
class multi_gpu_workbuf : public accuracy_test
{
};
// no instance without multiple devices
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(multi_gpu_workbuf);

TEST_P(multi_gpu_workbuf, distribute_bluestein_workspace)
{
    try
    {
        const auto& dist  = GetParam();
        const auto  token = dist.token();

        // Reference: the same logical transform on a single device.  Its
        // work buffer is what one device needs to run the whole transform.
        fft_params base = dist;
        base.ifields.clear();
        base.ofields.clear();
        rocfft_params ref{base};
        ASSERT_EQ(ref.setup_structs(), fft_status_success) << "reference plan: " << token;
        const size_t single_whole
            = *std::max_element(ref.workbuffersizes.begin(), ref.workbuffersizes.end());
        ASSERT_GT(single_whole, 0u) << "reference plan needs no work buffer: " << token;

        rocfft_params dist_params{dist};
        ASSERT_EQ(dist_params.setup_structs(), fft_status_success) << "distributed plan: " << token;
        const size_t max_per_device = *std::max_element(dist_params.workbuffersizes.begin(),
                                                        dist_params.workbuffersizes.end());

        // A device reaching the single-device size means the whole transform
        // ran on it, i.e. the gather/scatter fallback was taken instead of a
        // real multi-device decomposition.
        EXPECT_LT(max_per_device, single_whole)
            << "multi-device plan appears to have fallen back to single-device "
               "gather/scatter: a device requires a work buffer of size "
            << byte_size_to_str(max_per_device)
            << " while the single-device plan requires as much or less, i.e., "
            << byte_size_to_str(single_whole);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// same (pseudo-)random selection as the multi_gpu_adhoc_token accuracy tests
INSTANTIATE_TEST_SUITE_P(bluestein,
                         multi_gpu_workbuf,
                         ::testing::ValuesIn(param_generator_token(test_prob,
                                                                   multi_gpu_bluestein_tokens())),
                         multi_gpu_workbuf::TestName);

// Configurations whose plan creation must fail.
static const auto multi_gpu_invalid_tokens = {
    // clang-format off

    // In-place bricks sharing buffers (multi_gpu_tokens lists accepted ones): real bricks
    // covering the innermost length axis need its unit stride and padding, and if either brick
    // of a buffer covers all length axes, their common data must stay put in it.
    // whole to reversed slabs
    "complex_forward_len_30_single_ip_batch_1_ifield_brick_lower_0_0_upper_1_30_stride_30_1_dev_0_ofield_brick_lower_0_12_upper_1_30_stride_18_1_dev_0_brick_lower_0_0_upper_1_12_stride_12_1_dev_0",
    // batched whole to slabs
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_0_0_upper_4_12_stride_12_1_dev_0_brick_lower_0_12_upper_4_30_stride_18_1_dev_0",
    // batch chunks to slabs
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_1_30_stride_30_1_dev_0_brick_lower_1_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_0_0_upper_4_12_stride_12_1_dev_0_brick_lower_0_12_upper_4_30_stride_18_1_dev_0",
    // whole to reversed batch chunks
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_4_30_stride_30_1_dev_0_ofield_brick_lower_1_0_upper_4_30_stride_30_1_dev_0_brick_lower_0_0_upper_1_30_stride_30_1_dev_0",
    // unpadded and strided real slabs, forward and inverse
    "real_forward_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_8_stride_24_8_1_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_24_8_1_dev_0_ofield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0",
    "real_forward_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_8_stride_60_20_2_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_60_20_2_dev_0_ofield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0",
    "real_inverse_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0_ofield_brick_lower_0_0_0_upper_1_3_8_stride_24_8_1_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_24_8_1_dev_0",
    "real_inverse_len_6_8_single_ip_batch_1_ifield_brick_lower_0_0_0_upper_1_3_5_stride_15_5_1_dev_0_brick_lower_0_3_0_upper_1_6_5_stride_15_5_1_dev_0_ofield_brick_lower_0_0_0_upper_1_3_8_stride_60_20_2_dev_0_brick_lower_0_3_0_upper_1_6_8_stride_60_20_2_dev_0",
    // real chunks to strided Hermitian whole
    "real_forward_len_8_single_ip_batch_2_ifield_brick_lower_0_0_upper_1_8_stride_10_1_dev_0_brick_lower_1_0_upper_2_8_stride_10_1_dev_0_ofield_brick_lower_0_0_upper_2_5_stride_10_2_dev_0",
    // implicit whole to reversed slabs
    "complex_forward_len_30_single_ip_batch_1_ofield_brick_lower_0_12_upper_1_30_stride_18_1_dev_0_brick_lower_0_0_upper_1_12_stride_12_1_dev_0",
    // batched slabs to implicit whole
    "complex_forward_len_30_single_ip_batch_4_ifield_brick_lower_0_0_upper_4_12_stride_12_1_dev_0_brick_lower_0_12_upper_4_30_stride_18_1_dev_0",
    // clang-format on
};

class multi_gpu_invalid : public accuracy_test
{
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(multi_gpu_invalid);

TEST_P(multi_gpu_invalid, plan_creation_fails)
{
    rocfft_params rparam{GetParam()};
    bool          plan_creation_failed = false;
    try
    {
        rparam.setup_structs();
    }
    catch(std::runtime_error& e)
    {
        // other setup steps throw too, e.g., for a malformed token
        plan_creation_failed = std::string(e.what()) == "rocfft_plan_create failed";
    }
    EXPECT_TRUE(plan_creation_failed) << rparam.token();
}

INSTANTIATE_TEST_SUITE_P(tokens,
                         multi_gpu_invalid,
                         ::testing::ValuesIn(param_generator_token(test_prob,
                                                                   multi_gpu_invalid_tokens)),
                         multi_gpu_invalid::TestName);

// Meant for corner cases of the gather/scatter fallback internal to rocFFT, which a few ad hoc
// tokens would cover more effectively and cheaply (retirement planned under AIFFT-599).
std::vector<fft_params> param_generator_some_continuous_brick()
{
    if(mp_lib == fft_params::fft_mp_lib_none && mp_ranks != 1)
        throw std::runtime_error("Unexpected value of mp_ranks (" + std::to_string(mp_ranks)
                                 + ") without a multi-process library.");

    const size_t     total_num_devices  = mp_ranks * gpus_per_rank;
    constexpr size_t min_slow_axis_ncut = 2;
    // need at least min_slow_axis_ncut + 1 devices
    if(total_num_devices < min_slow_axis_ncut + 1)
        return {};

    std::vector<fft_params> params = param_generator_base(test_prob,
                                                          trans_type_range_full,
                                                          multi_gpu_sizes,
                                                          precision_range_sp_dp,
                                                          {min_non_unit_batch, 1},
                                                          generate_types,
                                                          stride_generator({{1}}),
                                                          stride_generator({{1}}),
                                                          ioffset_range_zero,
                                                          ooffset_range_zero,
                                                          place_range,
                                                          false /* : planar */);

    auto get_full_range = [](const fft_params& p, fft_io io) {
        auto ret = io == fft_io::fft_io_in ? p.ilength() : p.olength();
        ret.insert(ret.begin(), p.nbatch);
        return ret;
    };
    auto get_full_strides = [](const fft_params& p, fft_io io) {
        auto ret  = default_strides(p.transform_type, p.placement, io, p.length);
        auto dist = default_distance(p.transform_type, p.placement, io, p.length, p.nbatch);
        ret.insert(ret.begin(), dist);
        return ret;
    };
    static std::ranlux24_base gen(random_seed);

    const size_t slowest_axis_ncut = std::max(min_slow_axis_ncut, total_num_devices / 2);
    for(auto p = params.begin(); p != params.end();)
    {
        if((p->nbatch != 1 && p->nbatch < slowest_axis_ncut)
           || (p->nbatch == 1 && p->length[0] < slowest_axis_ncut)
           || p->length.back() < (total_num_devices - slowest_axis_ncut))
        {
            // no can do with this one
            p = params.erase(p);
            continue;
        }
        const size_t slowest_brick_axis = p->nbatch == 1 ? 1 : 0;
        if(slowest_brick_axis == p->dim())
        {
            // too few dimensions
            p = params.erase(p);
            continue;
        }
        // initialize field size and bricks
        for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
        {
            auto& fields = io == fft_io::fft_io_in ? p->ifields : p->ofields;
            fields.resize(1);
            fields[0].bricks.clear();
        }
        size_t const_brick_idx = 0;
        // in-place bricks at the same position share a buffer: split both sides alike
        std::vector<size_t> split_brick_idxs;
        // make slowest_axis_ncut bricks cutting the slowest axis in the layout
        for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
        {
            const bool replay = io == fft_io::fft_io_out && p->placement == fft_placement_inplace;
            if(replay && p->ifields[0].bricks.size() != total_num_devices)
                break;
            auto& bricks = io == fft_io::fft_io_in ? p->ifields[0].bricks : p->ofields[0].bricks;
            const auto full_range   = get_full_range(*p, io);
            const auto full_strides = get_full_strides(*p, io);
            const bool padded_rows  = p->is_real() && p->placement == fft_placement_inplace
                                     && p->is_forward() == (io == fft_io::fft_io_in);
            for(size_t b_idx = 0; b_idx < slowest_axis_ncut; b_idx++)
            {
                fft_params::fft_brick brick;
                brick.lower.resize(p->dim() + 1);
                brick.upper.resize(p->dim() + 1);
                brick.stride.resize(p->dim() + 1);
                for(size_t axis = p->dim() + 1; axis-- > 0;)
                {
                    if(axis == slowest_brick_axis)
                    {
                        brick.lower[axis] = b_idx * (full_range[axis] / slowest_axis_ncut);
                        brick.upper[axis]
                            = b_idx < slowest_axis_ncut - 1
                                  ? (b_idx + 1) * (full_range[axis] / slowest_axis_ncut)
                                  : full_range[axis];
                    }
                    else
                    {
                        brick.lower[axis] = 0;
                        brick.upper[axis] = full_range[axis];
                    }
                    if(axis > slowest_brick_axis)
                        brick.stride[axis] = full_strides[axis];
                    else
                    {
                        auto extent = brick.upper[axis + 1] - brick.lower[axis + 1];
                        if(padded_rows && axis + 1 == p->dim())
                            extent = 2 * (extent / 2 + 1);
                        brick.stride[axis] = brick.stride[axis + 1] * extent;
                    }
                }
                bricks.emplace_back(brick);
            }
            if(!replay)
            {
                // randomly pick one of the bricks created so far as one that we won't divide anymore
                std::uniform_int_distribution<size_t> dev_rng(0, slowest_axis_ncut - 1);
                const_brick_idx = dev_rng(gen);
            }
            while(bricks.size() < total_num_devices)
            {
                size_t split_brick_idx;
                if(replay)
                {
                    // replay the split brick index used for the input side
                    split_brick_idx = split_brick_idxs[bricks.size() - slowest_axis_ncut];
                }
                else
                {
                    std::uniform_int_distribution<size_t> rnd(0, bricks.size() - 1);
                    split_brick_idx = rnd(gen);
                    while(split_brick_idx == const_brick_idx)
                        split_brick_idx = rnd(gen);
                    split_brick_idxs.push_back(split_brick_idx);
                }
                auto& split_brick = bricks[split_brick_idx];
                if(split_brick.upper.back() - split_brick.lower.back() <= 1)
                {
                    if(verbose)
                        std::cout << "Unexpected small last-axis length encountered in "
                                     "param_generator_some_continuous_brick"
                                  << std::endl;
                    break;
                }
                // split bricks along the last axis, start with a simple copy
                auto other_half = split_brick;
                split_brick.upper.back()
                    = split_brick.lower.back()
                      + (split_brick.upper.back() - split_brick.lower.back()) / 2;
                other_half.lower.back() = split_brick.upper.back();
                // reset each split brick's strides to be contiguous
                split_brick.stride.back() = 1;
                other_half.stride.back()  = 1;
                for(size_t axis = p->dim(); axis-- > 0;)
                {
                    split_brick.stride[axis]
                        = split_brick.stride[axis + 1]
                          * (split_brick.upper[axis + 1] - split_brick.lower[axis + 1]);
                    other_half.stride[axis]
                        = other_half.stride[axis + 1]
                          * (other_half.upper[axis + 1] - other_half.lower[axis + 1]);
                }
                bricks.emplace_back(other_half);
            }
        }
        if(p->ifields.size() != 1 || p->ifields[0].bricks.size() != total_num_devices
           || p->ofields.size() != 1 || p->ofields[0].bricks.size() != total_num_devices)
        {
            // unexpected issue encountered while splitting
            p = params.erase(p);
            continue;
        }
        // assign ranks and devices, cycle through ranks first to make sure
        // all processes have something to do
        for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
        {
            auto& bricks = io == fft_io::fft_io_in ? p->ifields[0].bricks : p->ofields[0].bricks;
            for(size_t b_idx = 0; b_idx < bricks.size(); b_idx++)
            {
                bricks[b_idx].rank   = b_idx % mp_ranks;
                bricks[b_idx].device = (b_idx / mp_ranks) % gpus_per_rank;
            }
        }
        p->mp_lib = mp_lib;
        p++;
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(multi_gpu_some_continuous_brick,
                         accuracy_test,
                         ::testing::ValuesIn(param_generator_some_continuous_brick()),
                         accuracy_test::TestName);
