/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include <algorithm>
#include <numeric>
#include <tuple>

template <typename I, typename T>
static void host_spsort_coo(rocsparse_direction dir, host_coo_matrix<T, I>& A)
{
    const int64_t nnz = A.nnz;
    const I*      row = A.row_ind.data();
    const I*      col = A.col_ind.data();
    const T*      val = A.val.data();

    std::vector<int64_t> perm(nnz);
    std::iota(perm.begin(), perm.end(), 0);

    if(dir == rocsparse_direction_row)
    {
        std::stable_sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
            return std::tie(row[a], col[a]) < std::tie(row[b], col[b]);
        });
    }
    else
    {
        std::stable_sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
            return std::tie(col[a], row[a]) < std::tie(col[b], row[b]);
        });
    }

    std::vector<I> sorted_row(nnz);
    std::vector<I> sorted_col(nnz);
    std::vector<T> sorted_val(nnz);
    for(int64_t k = 0; k < nnz; ++k)
    {
        sorted_row[k] = row[perm[k]];
        sorted_col[k] = col[perm[k]];
        sorted_val[k] = val[perm[k]];
    }

    std::copy(sorted_row.begin(), sorted_row.end(), A.row_ind.data());
    std::copy(sorted_col.begin(), sorted_col.end(), A.col_ind.data());
    std::copy(sorted_val.begin(), sorted_val.end(), A.val.data());
}

template <typename I, typename T>
static void host_shuffle_coo(host_coo_matrix<T, I>& A)
{
    const int64_t nnz = A.nnz;
    I*            row = A.row_ind.data();
    I*            col = A.col_ind.data();
    T*            val = A.val.data();

    for(int64_t i = 0; i < nnz; ++i)
    {
        const int64_t j = random_generator<int64_t>(0, nnz - 1);
        std::swap(row[i], row[j]);
        std::swap(col[i], col[j]);
        std::swap(val[i], val[j]);
    }
}

static void set_spsort_inputs(rocsparse_handle       handle,
                              rocsparse_spsort_descr descr,
                              rocsparse_spsort_alg   alg,
                              rocsparse_direction    dir)
{
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_set_input(
        handle, descr, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr));
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_set_input(
        handle, descr, rocsparse_spsort_input_direction, &dir, sizeof(dir), nullptr));
}

template <typename I, typename T>
void testing_spsort_coo(const Arguments& arg)
{
    I                    M    = arg.M;
    I                    N    = arg.N;
    rocsparse_index_base base = arg.baseA;
    rocsparse_direction  dir  = arg.direction;
    rocsparse_spsort_alg alg  = arg.spsort_alg;

    // A batch count of one for A sorts the single matrix A into every batch of B.
    const int64_t batch_count_A = std::max<int64_t>(arg.batch_count_A, 1);
    const int64_t batch_count_B = std::max<int64_t>(arg.batch_count_B, 1);

    rocsparse_local_handle handle(arg);

    rocsparse_matrix_factory<T, I, I> matrix_factory(arg);

    host_coo_matrix<T, I> hA_single;
    matrix_factory.init_coo(hA_single, M, N, base);

    const int64_t nnz = hA_single.nnz;

    // A is padded between batches to check that its stride is honoured, B is packed.
    const int64_t batch_stride_A = (batch_count_A > 1) ? nnz + 3 : 0;
    const int64_t batch_stride_B = (batch_count_B > 1) ? nnz : 0;
    const int64_t size_A         = (batch_count_A - 1) * batch_stride_A + nnz;
    const int64_t size_B         = (batch_count_B - 1) * batch_stride_B + nnz;

    // The batches are uniform: they all share one shuffled sparsity pattern, and only their
    // values are scaled differently, so that a mix up between batches shows up in the result.
    host_dense_vector<I> hA_row(size_A);
    host_dense_vector<I> hA_col(size_A);
    host_dense_vector<T> hA_val(size_A);
    host_dense_vector<I> hB_row_gold(size_B);
    host_dense_vector<I> hB_col_gold(size_B);
    host_dense_vector<T> hB_val_gold(size_B);

    std::fill(hA_row.data(), hA_row.data() + size_A, static_cast<I>(-1));
    std::fill(hA_col.data(), hA_col.data() + size_A, static_cast<I>(-1));
    std::fill(hA_val.data(), hA_val.data() + size_A, static_cast<T>(-1));

    host_shuffle_coo(hA_single);
    for(int64_t batch = 0; batch < batch_count_B; ++batch)
    {
        const int64_t batch_A = (batch_count_A == 1) ? 0 : batch;

        host_coo_matrix<T, I> hA_batch(hA_single);
        for(int64_t k = 0; k < nnz; ++k)
        {
            hA_batch.val[k] = hA_batch.val[k] * static_cast<T>(batch_A + 1);
        }

        host_coo_matrix<T, I> hB_batch(hA_batch);
        host_spsort_coo(dir, hB_batch);

        if(batch < batch_count_A)
        {
            std::copy(hA_batch.row_ind.data(),
                      hA_batch.row_ind.data() + nnz,
                      hA_row.data() + batch * batch_stride_A);
            std::copy(hA_batch.col_ind.data(),
                      hA_batch.col_ind.data() + nnz,
                      hA_col.data() + batch * batch_stride_A);
            std::copy(hA_batch.val.data(),
                      hA_batch.val.data() + nnz,
                      hA_val.data() + batch * batch_stride_A);
        }
        std::copy(hB_batch.row_ind.data(),
                  hB_batch.row_ind.data() + nnz,
                  hB_row_gold.data() + batch * batch_stride_B);
        std::copy(hB_batch.col_ind.data(),
                  hB_batch.col_ind.data() + nnz,
                  hB_col_gold.data() + batch * batch_stride_B);
        std::copy(hB_batch.val.data(),
                  hB_batch.val.data() + nnz,
                  hB_val_gold.data() + batch * batch_stride_B);
    }

    // The in place sort keeps the padding of A.
    host_dense_vector<I> hA_row_gold(hA_row);
    host_dense_vector<I> hA_col_gold(hA_col);
    host_dense_vector<T> hA_val_gold(hA_val);
    for(int64_t batch = 0; batch < batch_count_A; ++batch)
    {
        std::copy(hB_row_gold.data() + batch * batch_stride_B,
                  hB_row_gold.data() + batch * batch_stride_B + nnz,
                  hA_row_gold.data() + batch * batch_stride_A);
        std::copy(hB_col_gold.data() + batch * batch_stride_B,
                  hB_col_gold.data() + batch * batch_stride_B + nnz,
                  hA_col_gold.data() + batch * batch_stride_A);
        std::copy(hB_val_gold.data() + batch * batch_stride_B,
                  hB_val_gold.data() + batch * batch_stride_B + nnz,
                  hA_val_gold.data() + batch * batch_stride_A);
    }

    device_dense_vector<I> dA_row(hA_row);
    device_dense_vector<I> dA_col(hA_col);
    device_dense_vector<T> dA_val(hA_val);
    device_dense_vector<I> dB_row(size_B);
    device_dense_vector<I> dB_col(size_B);
    device_dense_vector<T> dB_val(size_B);

    rocsparse_local_spmat matA(
        M, N, nnz, dA_row, dA_col, dA_val, get_indextype<I>(), base, get_datatype<T>());
    rocsparse_local_spmat matB(
        M, N, nnz, dB_row, dB_col, dB_val, get_indextype<I>(), base, get_datatype<T>());
    CHECK_ROCSPARSE_ERROR(rocsparse_coo_set_strided_batch(matA, batch_count_A, batch_stride_A));
    CHECK_ROCSPARSE_ERROR(rocsparse_coo_set_strided_batch(matB, batch_count_B, batch_stride_B));

    rocsparse_spsort_descr descr;
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_descr_create(handle, &descr, nullptr));
    set_spsort_inputs(handle, descr, alg, dir);

    // Analysis
    size_t buffer_size = 0;
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_buffer_size(
        handle, descr, matA, matB, rocsparse_spsort_stage_analysis, &buffer_size, nullptr));

    void* dbuffer = nullptr;
    CHECK_HIP_ERROR(rocsparse_hipMalloc(&dbuffer, buffer_size));
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort(
        handle, descr, matA, matB, rocsparse_spsort_stage_analysis, buffer_size, dbuffer, nullptr));
    CHECK_HIP_ERROR(rocsparse_hipFree(dbuffer));
    dbuffer = nullptr;

    // Compute
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_buffer_size(
        handle, descr, matA, matB, rocsparse_spsort_stage_compute, &buffer_size, nullptr));
    CHECK_HIP_ERROR(rocsparse_hipMalloc(&dbuffer, buffer_size));

    if(arg.unit_check)
    {
        // Out of place: B holds the sorted matrix and A is left unchanged.
        CHECK_ROCSPARSE_ERROR(rocsparse_spsort(handle,
                                               descr,
                                               matA,
                                               matB,
                                               rocsparse_spsort_stage_compute,
                                               buffer_size,
                                               dbuffer,
                                               nullptr));

        hB_row_gold.unit_check(dB_row);
        hB_col_gold.unit_check(dB_col);
        hB_val_gold.unit_check(dB_val);
        hA_row.unit_check(dA_row);
        hA_col.unit_check(dA_col);
        hA_val.unit_check(dA_val);

        // In place: A is sorted into itself.
        size_t in_place_buffer_size = 0;
        CHECK_ROCSPARSE_ERROR(rocsparse_spsort_buffer_size(handle,
                                                           descr,
                                                           matA,
                                                           matA,
                                                           rocsparse_spsort_stage_compute,
                                                           &in_place_buffer_size,
                                                           nullptr));
        void* in_place_dbuffer = nullptr;
        CHECK_HIP_ERROR(rocsparse_hipMalloc(&in_place_dbuffer, in_place_buffer_size));
        CHECK_ROCSPARSE_ERROR(rocsparse_spsort(handle,
                                               descr,
                                               matA,
                                               matA,
                                               rocsparse_spsort_stage_compute,
                                               in_place_buffer_size,
                                               in_place_dbuffer,
                                               nullptr));
        CHECK_HIP_ERROR(rocsparse_hipFree(in_place_dbuffer));

        hA_row_gold.unit_check(dA_row);
        hA_col_gold.unit_check(dA_col);
        hA_val_gold.unit_check(dA_val);
    }

    if(arg.timing)
    {
        const double gpu_time_used
            = rocsparse_clients::run_benchmark(arg,
                                               rocsparse_spsort,
                                               handle,
                                               descr,
                                               (rocsparse_const_spmat_descr)matA,
                                               (rocsparse_spmat_descr)matB,
                                               rocsparse_spsort_stage_compute,
                                               buffer_size,
                                               dbuffer,
                                               nullptr);

        const double gbyte_count = spsort_coo_gbyte_count<I, T>(nnz, batch_count_B);
        const double gpu_gbyte   = get_gpu_gbyte(gpu_time_used, gbyte_count);

        display_timing_info(display_key_t::M,
                            M,
                            display_key_t::N,
                            N,
                            display_key_t::nnz,
                            nnz,
                            display_key_t::batch_count_A,
                            batch_count_A,
                            display_key_t::batch_count_B,
                            batch_count_B,
                            display_key_t::dir,
                            rocsparse_direction2string(dir),
                            display_key_t::bandwidth,
                            gpu_gbyte,
                            display_key_t::time_ms,
                            get_gpu_time_msec(gpu_time_used));
    }

    CHECK_HIP_ERROR(rocsparse_hipFree(dbuffer));
    CHECK_ROCSPARSE_ERROR(rocsparse_spsort_descr_destroy(handle, descr, nullptr));
}

#define INSTANTIATE(ITYPE, TTYPE)                                                 \
    template void testing_spsort_coo<ITYPE, TTYPE>(const Arguments& arg)

INSTANTIATE(int32_t, float);
INSTANTIATE(int32_t, double);
INSTANTIATE(int32_t, rocsparse_float_complex);
INSTANTIATE(int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, float);
INSTANTIATE(int64_t, double);
INSTANTIATE(int64_t, rocsparse_float_complex);
INSTANTIATE(int64_t, rocsparse_double_complex);
void testing_spsort_coo_extra(const Arguments& arg) {}
