/*! \file */
/* ************************************************************************
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "testing.hpp"

//
//
//
enum testing_bsrgemm_scenario
{
    testing_bsrgemm_scenario_none,
    testing_bsrgemm_scenario_alpha,
    testing_bsrgemm_scenario_beta,
    testing_bsrgemm_scenario_alpha_and_beta,
};

template <typename T>
void testing_bsrgemm(const Arguments& arg)
{
    rocsparse_int         M         = arg.M;
    rocsparse_int         N         = arg.N;
    rocsparse_int         K         = arg.K;
    rocsparse_int         block_dim = arg.block_dim;
    rocsparse_direction   dir       = arg.direction;
    rocsparse_operation   transA    = arg.transA;
    rocsparse_operation   transB    = arg.transB;
    rocsparse_index_base  baseA     = arg.baseA;
    rocsparse_index_base  baseB     = arg.baseB;
    rocsparse_index_base  baseC     = arg.baseC;
    rocsparse_index_base  baseD     = arg.baseD;
    static constexpr bool full_rank = false;

    rocsparse_int Mb = (M + block_dim - 1) / block_dim;
    rocsparse_int Nb = (N + block_dim - 1) / block_dim;
    rocsparse_int Kb = (K + block_dim - 1) / block_dim;

    T v_alpha = arg.get_alpha<T>(), v_beta = arg.get_beta<T>();

    // Create rocsparse handle
    rocsparse_local_handle handle;

    // Create matrix descriptor
    rocsparse_local_mat_descr descrA;
    rocsparse_local_mat_descr descrB;
    rocsparse_local_mat_descr descrC;
    rocsparse_local_mat_descr descrD;
    // Set matrix index base
    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descrA, baseA));
    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descrB, baseB));
    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descrC, baseC));
    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descrD, baseD));

    // Create matrix info for C
    rocsparse_local_mat_info info;

    void* dbuffer = nullptr;

#define PARAMS_BUFFER_SIZE(alpha, beta, A, B, C, D, out_buffer_size)                               \
    handle, dir, transA, transB, A.mb, C.nb, A.nb, block_dim, alpha, descrA, A.nnzb, A.ptr, A.ind, \
        descrB, B.nnzb, B.ptr, B.ind, beta, descrD, D.nnzb, D.ptr, D.ind, info, &out_buffer_size

#define PARAMS_NNZB(A, B, C, D, out_nnzb)                                                          \
    handle, dir, transA, transB, A.mb, C.nb, A.nb, block_dim, descrA, A.nnzb, A.ptr, A.ind,        \
        descrB, B.nnzb, B.ptr, B.ind, descrD, D.nnzb, D.ptr, D.ind, descrC, C.ptr, out_nnzb, info, \
        dbuffer

#define PARAMS(alpha, beta, A, B, C, D)                                                            \
    handle, dir, transA, transB, A.mb, C.nb, A.nb, block_dim, alpha, descrA, A.nnzb, A.val, A.ptr, \
        A.ind, descrB, B.nnzb, B.val, B.ptr, B.ind, beta, descrD, D.nnzb, D.val, D.ptr, D.ind,     \
        descrC, C.val, C.ptr, C.ind, info, dbuffer

    // 4 Scenarios need to be tested:

    // Scenario 1: alpha == nullptr && beta == nullptr
    // Scenario 2: alpha != nullptr && beta == nullptr
    // Scenario 3: alpha == nullptr && beta != nullptr
    // Scenario 4: alpha != nullptr && beta != nullptr

    // alpha == -99 means test for alpha == nullptr
    // beta  == -99 means test for beta == nullptr
    testing_bsrgemm_scenario scenario = testing_bsrgemm_scenario_none;
    if(v_alpha != static_cast<T>(-99) && v_beta == static_cast<T>(-99))
    {
        scenario = testing_bsrgemm_scenario_alpha;
    }
    else if(v_alpha == static_cast<T>(-99) && v_beta != static_cast<T>(-99))
    {
        scenario = testing_bsrgemm_scenario_beta;
    }
    else if(v_alpha != static_cast<T>(-99) && v_beta != static_cast<T>(-99))
    {
        scenario = testing_bsrgemm_scenario_alpha_and_beta;
    }

    host_dense_vector<T> h_alpha(0), h_beta(0);
    switch(scenario)
    {
    case testing_bsrgemm_scenario_none:
    {
        break;
    }
    case testing_bsrgemm_scenario_alpha:
    {
        h_alpha.resize(1);
        *h_alpha = v_alpha;
        break;
    }
    case testing_bsrgemm_scenario_beta:
    {
        h_beta.resize(1);
        *h_beta = v_beta;
        break;
    }
    case testing_bsrgemm_scenario_alpha_and_beta:
    {
        h_alpha.resize(1);
        *h_alpha = v_alpha;
        h_beta.resize(1);
        *h_beta = v_beta;
        break;
    }
    }

    // Declare host and device objects.
    host_gebsr_matrix<T>   h_A, h_B, h_C, h_D;
    device_gebsr_matrix<T> d_A;

    // Initialize matrices.
    rocsparse_matrix_factory<T>        matrix_factory(arg, arg.timing ? false : true, full_rank);
    rocsparse_matrix_factory_random<T> rf(full_rank);

    matrix_factory.init_bsr(h_A, d_A, Mb, Kb, baseA);

    M = Mb * d_A.row_block_dim;
    K = Kb * d_A.col_block_dim;

    switch(scenario)
    {
    case testing_bsrgemm_scenario_none:
    {
        break;
    }
    case testing_bsrgemm_scenario_alpha:
    {
        h_B.define(dir, Kb, Nb, 0, block_dim, block_dim, baseB);
        rf.init_gebsr(h_B.ptr,
                      h_B.ind,
                      h_B.val,
                      h_B.dir,
                      h_B.mb,
                      h_B.nb,
                      h_B.nnzb,
                      h_B.row_block_dim,
                      h_B.col_block_dim,
                      h_B.base,
                      rocsparse_matrix_type_general,
                      rocsparse_fill_mode_lower,
                      rocsparse_storage_mode_sorted);

        break;
    }
    case testing_bsrgemm_scenario_beta:
    {
        h_D.define(dir, Mb, Nb, 0, block_dim, block_dim, baseD);
        rf.init_gebsr(h_D.ptr,
                      h_D.ind,
                      h_D.val,
                      h_D.dir,
                      h_D.mb,
                      h_D.nb,
                      h_D.nnzb,
                      h_D.row_block_dim,
                      h_D.col_block_dim,
                      h_D.base,
                      rocsparse_matrix_type_general,
                      rocsparse_fill_mode_lower,
                      rocsparse_storage_mode_sorted);
        break;
    }
    case testing_bsrgemm_scenario_alpha_and_beta:
    {
        h_B.define(dir, Kb, Nb, 0, block_dim, block_dim, baseB);
        rf.init_gebsr(h_B.ptr,
                      h_B.ind,
                      h_B.val,
                      h_B.dir,
                      h_B.mb,
                      h_B.nb,
                      h_B.nnzb,
                      h_B.row_block_dim,
                      h_B.col_block_dim,
                      h_B.base,
                      rocsparse_matrix_type_general,
                      rocsparse_fill_mode_lower,
                      rocsparse_storage_mode_sorted);

        h_D.define(dir, Mb, Nb, 0, block_dim, block_dim, baseD);
        rf.init_gebsr(h_D.ptr,
                      h_D.ind,
                      h_D.val,
                      h_D.dir,
                      h_D.mb,
                      h_D.nb,
                      h_D.nnzb,
                      h_D.row_block_dim,
                      h_D.col_block_dim,
                      h_D.base,
                      rocsparse_matrix_type_general,
                      rocsparse_fill_mode_lower,
                      rocsparse_storage_mode_sorted);
        break;
    }
    }

    h_C.define(dir, Mb, Nb, 0, block_dim, block_dim, baseC);

    // Declare device objects.
    device_gebsr_matrix<T> d_B(h_B), d_C(h_C), d_D(h_D);
    device_dense_vector<T> d_alpha(h_alpha), d_beta(h_beta);

    // Obtain required buffer size
    size_t buffer_size;
    CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host));
    CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm_buffer_size<T>(
        PARAMS_BUFFER_SIZE(h_alpha, h_beta, d_A, d_B, d_C, d_D, buffer_size)));

    CHECK_HIP_ERROR(rocsparse_hipMalloc(&dbuffer, buffer_size));

    if(arg.unit_check)
    {
        // normalize
        rocsparse_vector_utils<T>::normalize(h_A.val);

        d_A.val.transfer_from(h_A.val);

        // Host calculation
        rocsparse_int out_nnzb;

        host_bsrgemm_nnzb<T, rocsparse_int, rocsparse_int>(h_A.mb,
                                                           h_C.nb,
                                                           h_A.nb,
                                                           h_A.row_block_dim,
                                                           h_alpha,
                                                           h_A.ptr,
                                                           h_A.ind,
                                                           h_B.ptr,
                                                           h_B.ind,
                                                           h_beta,
                                                           h_D.ptr,
                                                           h_D.ind,
                                                           h_C.ptr,
                                                           &out_nnzb,
                                                           h_A.base,
                                                           h_B.base,
                                                           h_C.base,
                                                           h_D.base);

        h_C.define(
            h_C.dir, h_C.mb, h_C.nb, out_nnzb, h_C.row_block_dim, h_C.col_block_dim, h_C.base);

        host_bsrgemm<T, rocsparse_int, rocsparse_int>(dir,
                                                      h_A.mb,
                                                      h_C.nb,
                                                      h_A.nb,
                                                      h_A.row_block_dim,
                                                      h_alpha,
                                                      h_A.ptr,
                                                      h_A.ind,
                                                      h_A.val,
                                                      h_B.ptr,
                                                      h_B.ind,
                                                      h_B.val,
                                                      h_beta,
                                                      h_D.ptr,
                                                      h_D.ind,
                                                      h_D.val,
                                                      h_C.ptr,
                                                      h_C.ind,
                                                      h_C.val,
                                                      h_A.base,
                                                      h_B.base,
                                                      h_C.base,
                                                      h_D.base);

        // GPU with pointer mode host
        host_scalar<rocsparse_int> h_out_nnz;
        CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host));

        CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm_nnzb(PARAMS_NNZB(d_A, d_B, d_C, d_D, h_out_nnz)));

        d_C.define(
            d_C.dir, d_C.mb, d_C.nb, *h_out_nnz, d_C.row_block_dim, d_C.col_block_dim, d_C.base);
        CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm<T>(PARAMS(h_alpha, h_beta, d_A, d_B, d_C, d_D)));
        if(ROCSPARSE_REPRODUCIBILITY)
        {
            rocsparse_reproducibility::save("C pointer mode host", d_C);
        }
        h_C.near_check(d_C);

        // GPU with pointer mode host
        device_scalar<rocsparse_int> d_out_nnz;
        CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device));
        CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm_nnzb(PARAMS_NNZB(d_A, d_B, d_C, d_D, d_out_nnz)));
        host_scalar<rocsparse_int> h_out_nnz2(d_out_nnz);
        d_C.define(
            d_C.dir, d_C.mb, d_C.nb, *h_out_nnz2, d_C.row_block_dim, d_C.col_block_dim, d_C.base);
        CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm<T>(PARAMS(d_alpha, d_beta, d_A, d_B, d_C, d_D)));
        if(ROCSPARSE_REPRODUCIBILITY)
        {
            rocsparse_reproducibility::save("C pointer mode device", d_C);
        }
        h_C.near_check(d_C);
    }

    if(arg.timing)
    {

        CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host));

        // Warm up
        rocsparse_int out_nnz;
        CHECK_ROCSPARSE_ERROR(rocsparse_bsrgemm_nnzb(PARAMS_NNZB(d_A, d_B, d_C, d_D, &out_nnz)));
        d_C.define(
            d_C.dir, d_C.mb, d_C.nb, out_nnz, d_C.row_block_dim, d_C.col_block_dim, d_C.base);

        const double gpu_solve_time_used = rocsparse_clients::run_benchmark(
            arg, rocsparse_bsrgemm<T>, PARAMS(h_alpha, h_beta, d_A, d_B, d_C, d_D));

        CHECK_HIP_ERROR(hipDeviceSynchronize());

        double gflop_count = bsrgemm_gflop_count<T, rocsparse_int, rocsparse_int>(
            Mb, d_A.row_block_dim, h_alpha, h_A.ptr, h_A.ind, h_B.ptr, h_beta, h_D.ptr, h_A.base);
        double gbyte_count = bsrgemm_gbyte_count<T, rocsparse_int, rocsparse_int>(
            Mb, Nb, Kb, d_A.row_block_dim, d_A.nnzb, d_B.nnzb, d_C.nnzb, d_D.nnzb, h_alpha, h_beta);

        double gpu_gflops = get_gpu_gflops(gpu_solve_time_used, gflop_count);
        double gpu_gbyte  = get_gpu_gbyte(gpu_solve_time_used, gbyte_count);

        char alpha[32], beta[32];
        sprintf(alpha, "null");
        sprintf(beta, "null");
        if(h_alpha.data() != nullptr)
        {
            std::stringstream ss;
            ss << *h_alpha;
            sprintf(alpha, "%s", ss.str().c_str());
        }

        if(h_beta.data() != nullptr)
        {
            std::stringstream ss;
            ss << *h_beta;
            sprintf(beta, "%s", ss.str().c_str());
        }

        display_timing_info(display_key_t::trans_A,
                            rocsparse_operation2string(transA),
                            display_key_t::trans_B,
                            rocsparse_operation2string(transB),
                            display_key_t::Mb,
                            Mb,
                            display_key_t::Nb,
                            Nb,
                            display_key_t::Kb,
                            Kb,
                            display_key_t::bdim,
                            block_dim,
                            display_key_t::nnzb_A,
                            d_A.nnzb,
                            display_key_t::nnzb_B,
                            d_B.nnzb,
                            display_key_t::nnzb_C,
                            d_C.nnzb,
                            display_key_t::nnzb_D,
                            d_D.nnzb,
                            display_key_t::alpha,
                            alpha,
                            display_key_t::beta,
                            beta,
                            display_key_t::gflops,
                            gpu_gflops,
                            display_key_t::bandwidth,
                            gpu_gbyte,
                            display_key_t::time_ms,
                            get_gpu_time_msec(gpu_solve_time_used));
    }

    // Free buffer
    CHECK_HIP_ERROR(rocsparse_hipFree(dbuffer));

#undef PARAMS
#undef PARAMS_NNZB
#undef PARAMS_BUFFER_SIZE
}

#define INSTANTIATE(TYPE)                                              \
    template void testing_bsrgemm<TYPE>(const Arguments& arg)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(rocsparse_float_complex);
INSTANTIATE(rocsparse_double_complex);
void testing_bsrgemm_extra(const Arguments& arg) {}
