/*! \file */
/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "rocsparse_enum.hpp"
#include "testing.hpp"

template <typename T>
void testing_gebsr2gebsr(const Arguments& arg)
{
    rocsparse_matrix_factory<T> matrix_factory(arg);
    rocsparse_int               M               = arg.M;
    rocsparse_int               N               = arg.N;
    rocsparse_index_base        base_A          = arg.baseA;
    rocsparse_index_base        base_C          = arg.baseB;
    rocsparse_direction         direction       = arg.direction;
    rocsparse_int               row_block_dim_A = arg.row_block_dimA;
    rocsparse_int               col_block_dim_A = arg.col_block_dimA;
    rocsparse_int               row_block_dim_C = arg.row_block_dimB;
    rocsparse_int               col_block_dim_C = arg.col_block_dimB;

    // Create rocsparse handle
    rocsparse_local_handle handle;

    rocsparse_local_mat_descr descr_A;
    rocsparse_local_mat_descr descr_C;

    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descr_A, base_A));
    CHECK_ROCSPARSE_ERROR(rocsparse_set_mat_index_base(descr_C, base_C));

    // Declare and initialize matrices.
    host_gebsr_matrix<T> hA;
    matrix_factory.init_gebsr(hA);

    device_gebsr_matrix<T> dA(hA);

    M = dA.mb * dA.row_block_dim;
    N = dA.nb * dA.col_block_dim;

    rocsparse_int Mb_A = dA.mb;
    rocsparse_int Nb_A = dA.nb;
    rocsparse_int Mb_C = (M + row_block_dim_C - 1) / row_block_dim_C;
    rocsparse_int Nb_C = (N + col_block_dim_C - 1) / col_block_dim_C;

    device_gebsr_matrix<T> dC(direction, Mb_C, Nb_C, 0, row_block_dim_C, col_block_dim_C, base_C);

    size_t buffer_size = 0;
    CHECK_ROCSPARSE_ERROR(rocsparse_gebsr2gebsr_buffer_size<T>(handle,
                                                               direction,
                                                               dA.mb,
                                                               dA.nb,
                                                               dA.nnzb,
                                                               descr_A,
                                                               dA.val,
                                                               dA.ptr,
                                                               dA.ind,
                                                               row_block_dim_A,
                                                               col_block_dim_A,
                                                               row_block_dim_C,
                                                               col_block_dim_C,
                                                               &buffer_size));

    void* dbuffer;
    CHECK_HIP_ERROR(rocsparse_hipMalloc(&dbuffer, buffer_size));

    CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host));

    host_scalar<rocsparse_int> hnnzb_C;
    CHECK_ROCSPARSE_ERROR(rocsparse_gebsr2gebsr_nnz(handle,
                                                    direction,
                                                    dA.mb,
                                                    dA.nb,
                                                    dA.nnzb,
                                                    descr_A,
                                                    dA.ptr,
                                                    dA.ind,
                                                    row_block_dim_A,
                                                    col_block_dim_A,
                                                    descr_C,
                                                    dC.ptr,
                                                    row_block_dim_C,
                                                    col_block_dim_C,
                                                    hnnzb_C,
                                                    dbuffer));

    CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device));

    device_scalar<rocsparse_int> dnnzb_C;
    CHECK_ROCSPARSE_ERROR(rocsparse_gebsr2gebsr_nnz(handle,
                                                    direction,
                                                    dA.mb,
                                                    dA.nb,
                                                    dA.nnzb,
                                                    descr_A,
                                                    dA.ptr,
                                                    dA.ind,
                                                    row_block_dim_A,
                                                    col_block_dim_A,
                                                    descr_C,
                                                    dC.ptr,
                                                    row_block_dim_C,
                                                    col_block_dim_C,
                                                    dnnzb_C,
                                                    dbuffer));

    dC.define(direction, Mb_C, Nb_C, *hnnzb_C, row_block_dim_C, col_block_dim_C, base_C);

    if(arg.unit_check)
    {
        dnnzb_C.unit_check(hnnzb_C);

        // Finish conversion
        CHECK_ROCSPARSE_ERROR(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host));
        CHECK_ROCSPARSE_ERROR(rocsparse_gebsr2gebsr<T>(handle,
                                                       direction,
                                                       dA.mb,
                                                       dA.nb,
                                                       dA.nnzb,
                                                       descr_A,
                                                       dA.val,
                                                       dA.ptr,
                                                       dA.ind,
                                                       row_block_dim_A,
                                                       col_block_dim_A,
                                                       descr_C,
                                                       dC.val,
                                                       dC.ptr,
                                                       dC.ind,
                                                       row_block_dim_C,
                                                       col_block_dim_C,
                                                       dbuffer));

        // Host solution
        host_gebsr_matrix<T> hC_gold(
            direction, Mb_C, Nb_C, *hnnzb_C, row_block_dim_C, col_block_dim_C, base_C);
        host_gebsr_to_gebsr(direction,
                            hA.mb,
                            hA.nb,
                            hA.nnzb,
                            hA.val,
                            hA.ptr,
                            hA.ind,
                            row_block_dim_A,
                            col_block_dim_A,
                            base_A,
                            hC_gold.val,
                            hC_gold.ptr,
                            hC_gold.ind,
                            row_block_dim_C,
                            col_block_dim_C,
                            base_C);
        hC_gold.near_check(dC);
    }

    if(arg.timing)
    {

        const double gpu_time_used = rocsparse_clients::run_benchmark(arg,
                                                                      rocsparse_gebsr2gebsr<T>,
                                                                      handle,
                                                                      direction,
                                                                      dA.mb,
                                                                      dA.nb,
                                                                      dA.nnzb,
                                                                      descr_A,
                                                                      dA.val,
                                                                      dA.ptr,
                                                                      dA.ind,
                                                                      row_block_dim_A,
                                                                      col_block_dim_A,
                                                                      descr_C,
                                                                      dC.val,
                                                                      dC.ptr,
                                                                      dC.ind,
                                                                      row_block_dim_C,
                                                                      col_block_dim_C,
                                                                      dbuffer);

        double gbyte_count = gebsr2gebsr_gbyte_count<T>(dA.mb,
                                                        dC.mb,
                                                        row_block_dim_A,
                                                        col_block_dim_A,
                                                        row_block_dim_C,
                                                        col_block_dim_C,
                                                        dA.nnzb,
                                                        dC.nnzb);

        double gpu_gbyte = get_gpu_gbyte(gpu_time_used, gbyte_count);

        display_timing_info(display_key_t::M,
                            M,
                            display_key_t::N,
                            N,
                            display_key_t::Mb_A,
                            Mb_A,
                            display_key_t::Nb_A,
                            Nb_A,
                            display_key_t::Mb_C,
                            Mb_C,
                            display_key_t::Nb_C,
                            Nb_C,
                            display_key_t::rbdim_A,
                            row_block_dim_A,
                            display_key_t::cbdim_A,
                            col_block_dim_A,
                            display_key_t::rbdim_C,
                            row_block_dim_C,
                            display_key_t::cbdim_C,
                            col_block_dim_C,
                            display_key_t::nnzb_A,
                            dA.nnzb,
                            display_key_t::nnzb_C,
                            dC.nnzb,
                            display_key_t::bandwidth,
                            gpu_gbyte,
                            display_key_t::time_ms,
                            get_gpu_time_msec(gpu_time_used));
    }

    // Free buffer
    CHECK_HIP_ERROR(rocsparse_hipFree(dbuffer));
}

#define INSTANTIATE(TYPE)                                                  \
    template void testing_gebsr2gebsr<TYPE>(const Arguments& arg)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(rocsparse_float_complex);
INSTANTIATE(rocsparse_double_complex);
void testing_gebsr2gebsr_extra(const Arguments& arg) {}
