/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

#define ROCBLAS_BETA_FEATURES_API
#include "testing_common.hpp"

template <typename Ti, typename To, typename Tc>
void testing_gemm_strided_batched_ex_get_solutions(const Arguments& arg)
{
    rocblas_gemm_algo algo = rocblas_gemm_algo_solution_index;
    int32_t           solution_index(arg.solution_index);
    uint32_t          flags(arg.flags);

    bool alpha_isnan = arg.alpha_isnan<Tc>();
    bool beta_isnan  = arg.beta_isnan<Tc>();
    if(!std::is_same_v<
           To,
           float> && !std::is_same_v<To, double> && !std::is_same_v<To, rocblas_half> && !rocblas_is_complex<To> && (alpha_isnan || beta_isnan))
        return; // Exclude integers or other types which don't support NaN

    Tc h_alpha_Tc = arg.get_alpha<Tc>();
    Tc h_beta_Tc  = arg.get_beta<Tc>();

    rocblas_local_handle handle{arg};
    auto                 transA = char2rocblas_operation(arg.transA);
    auto                 transB = char2rocblas_operation(arg.transB);
    int                  M = arg.M, N = arg.N, K = arg.K;
    int                  lda = arg.lda, ldb = arg.ldb, ldc = arg.ldc, ldd = arg.ldd;
    // dropping sign bit as test strides are positive, and no int64 host_strided_batch_matrix operator[]
    size_t stride_a = arg.stride_a, stride_b = arg.stride_b;
    size_t stride_c = arg.stride_c, stride_d = arg.stride_d;
    auto   A_row       = transA == rocblas_operation_none ? M : std::max(K, 1);
    auto   A_col       = transA == rocblas_operation_none ? std::max(K, 1) : M;
    auto   B_row       = transB == rocblas_operation_none ? std::max(K, 1) : N;
    auto   B_col       = transB == rocblas_operation_none ? N : std::max(K, 1);
    int    batch_count = arg.batch_count;
    auto   d_type      = arg.d_type;

    // check for invalid sizes
    bool invalid_size = M < 0 || N < 0 || K < 0 || lda < A_row || ldb < B_row || ldc < M || ldd < M
                        || batch_count < 0;
    if(!invalid_size && (!M || !N || !batch_count))
    {
        EXPECT_ROCBLAS_STATUS(rocblas_gemm_strided_batched_ex_get_solutions(handle,
                                                                            transA,
                                                                            transB,
                                                                            M,
                                                                            N,
                                                                            K,
                                                                            &h_alpha_Tc,
                                                                            nullptr,
                                                                            arg.a_type,
                                                                            lda,
                                                                            stride_a,
                                                                            nullptr,
                                                                            arg.b_type,
                                                                            ldb,
                                                                            stride_b,
                                                                            &h_beta_Tc,
                                                                            nullptr,
                                                                            arg.c_type,
                                                                            ldc,
                                                                            stride_c,
                                                                            nullptr,
                                                                            arg.d_type,
                                                                            ldd,
                                                                            stride_d,
                                                                            batch_count,
                                                                            arg.compute_type,
                                                                            algo,
                                                                            rocblas_gemm_flags_none,
                                                                            nullptr,
                                                                            nullptr),
                              rocblas_status_invalid_pointer);
        rocblas_int size = -1;
        CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_ex_get_solutions(handle,
                                                                          transA,
                                                                          transB,
                                                                          M,
                                                                          N,
                                                                          K,
                                                                          &h_alpha_Tc,
                                                                          nullptr,
                                                                          arg.a_type,
                                                                          lda,
                                                                          stride_a,
                                                                          nullptr,
                                                                          arg.b_type,
                                                                          ldb,
                                                                          stride_b,
                                                                          &h_beta_Tc,
                                                                          nullptr,
                                                                          arg.c_type,
                                                                          ldc,
                                                                          stride_c,
                                                                          nullptr,
                                                                          arg.d_type,
                                                                          ldd,
                                                                          stride_d,
                                                                          batch_count,
                                                                          arg.compute_type,
                                                                          algo,
                                                                          rocblas_gemm_flags_none,
                                                                          nullptr,
                                                                          &size));
        EXPECT_EQ(size, 0);
        return;
    }

    if(invalid_size || !M || !N || !batch_count)
    {
        EXPECT_ROCBLAS_STATUS(rocblas_gemm_strided_batched_ex(handle,
                                                              transA,
                                                              transB,
                                                              M,
                                                              N,
                                                              K,
                                                              nullptr,
                                                              nullptr,
                                                              arg.a_type,
                                                              lda,
                                                              stride_a,
                                                              nullptr,
                                                              arg.b_type,
                                                              ldb,
                                                              stride_b,
                                                              nullptr,
                                                              nullptr,
                                                              arg.c_type,
                                                              ldc,
                                                              stride_c,
                                                              nullptr,
                                                              arg.d_type,
                                                              ldd,
                                                              stride_d,
                                                              batch_count,
                                                              arg.compute_type,
                                                              algo,
                                                              solution_index,
                                                              flags),
                              invalid_size ? rocblas_status_invalid_size : rocblas_status_success);
        return;
    }

    // update after invalid checks
    if(!arg.outofplace)
    {
        ldd      = ldc;
        stride_d = stride_c;
        d_type   = arg.c_type;
    }

    // Allocate device memory
    DEVICE_MEMCHECK(
        device_strided_batch_matrix<Ti>, dA, (A_row, A_col, lda, stride_a, batch_count));
    DEVICE_MEMCHECK(
        device_strided_batch_matrix<Ti>, dB, (B_row, B_col, ldb, stride_b, batch_count));
    // if C!=D, allocate C and D normally
    // if C==D, allocate C big enough for the larger of C and D; D points to C
    DEVICE_MEMCHECK(device_strided_batch_matrix<To>, dC, (M, N, ldc, stride_c, batch_count));
    device_strided_batch_matrix<To> dD
        = (arg.outofplace) ? device_strided_batch_matrix<To>(M, N, ldd, stride_d, batch_count)
                           : device_strided_batch_matrix<To>(0, 1, 1, 1, 1);
    CHECK_DEVICE_ALLOCATION(dD.memcheck());
    device_strided_batch_matrix<To>& dDref = (arg.outofplace) ? dD : dC;

    DEVICE_MEMCHECK(device_vector<Tc>, d_alpha_Tc, (1));
    DEVICE_MEMCHECK(device_vector<Tc>, d_beta_Tc, (1));

#define GEMM_SB_EX_ARGS                                                                          \
    handle, transA, transB, M, N, K, &h_alpha_Tc, dA, arg.a_type, lda, stride_a, dB, arg.b_type, \
        ldb, stride_b, &h_beta_Tc, dC, arg.c_type, ldc, stride_c, dDref, d_type, ldd, stride_d,  \
        batch_count, arg.compute_type, algo
#define rocblas_gemm_strided_batched_exM(...) rocblas_gemm_strided_batched_ex(__VA_ARGS__)

    // bad arg
    EXPECT_ROCBLAS_STATUS(rocblas_gemm_strided_batched_ex_get_solutions(
                              GEMM_SB_EX_ARGS, rocblas_gemm_flags_none, nullptr, nullptr),
                          rocblas_status_invalid_pointer);

    // Get number of solutions
    rocblas_int size;
    CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_ex_get_solutions(
        GEMM_SB_EX_ARGS, rocblas_gemm_flags_none, nullptr, &size));

    rocblas_int              size_large = size * 2;
    std::vector<rocblas_int> ary(size_large, 0);

    if(size == 0)
        GTEST_SKIP() << "Backend returning 0 valid solutions";

    if(size >= 2)
    {
        rocblas_int size_small = size / 2;
        CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_ex_get_solutions(
            GEMM_SB_EX_ARGS, rocblas_gemm_flags_none, ary.data(), &size_small));
        EXPECT_EQ(ary[size_small], 0);
    }

    CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_ex_get_solutions(
        GEMM_SB_EX_ARGS, rocblas_gemm_flags_none, ary.data(), &size_large));
    EXPECT_EQ(ary[size], 0);
    EXPECT_EQ(ary[size_large - 1], 0);

    for(auto sol : ary)
    {
        CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_exM(
            GEMM_SB_EX_ARGS, sol, rocblas_gemm_flags_check_solution_index));
    }

    // Testing 0 and -1 values work (uses default solution)
    CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_exM(
        GEMM_SB_EX_ARGS, 0, rocblas_gemm_flags_check_solution_index));
    CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_exM(
        GEMM_SB_EX_ARGS, -1, rocblas_gemm_flags_check_solution_index));
    // always have rocblas fallback
    // CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_exM(
    //     GEMM_SB_EX_ARGS, c_rocblas_source_solution, rocblas_gemm_flags_check_solution_index));
}

// There is no strided batched by-type API: strided batched problems use
// rocblas_gemm_ex_get_solutions_by_type. It lists every solution that matches the types,
// regardless of the problem, so it is tested once per type combination instead of in every
// get_solutions test. Its list must contain every solution that
// rocblas_gemm_strided_batched_ex_get_solutions returns for a problem of those types. That is
// checked on a few representative problems: a square problem for each transpose pair, and the
// two gemv shapes (M == 1, N == 1), for which rocBLAS adds its source gemv solution.
template <typename Ti, typename To, typename Tc>
void testing_gemm_strided_batched_ex_get_solutions_by_type(const Arguments& arg)
{
    rocblas_local_handle handle{arg};

    // bad arg
    EXPECT_ROCBLAS_STATUS(rocblas_gemm_ex_get_solutions_by_type(handle,
                                                                arg.a_type,
                                                                arg.c_type,
                                                                arg.compute_type,
                                                                rocblas_gemm_flags_none,
                                                                nullptr,
                                                                nullptr),
                          rocblas_status_invalid_pointer);

    // Get number of solutions
    rocblas_int size_type;
    CHECK_ROCBLAS_ERROR(rocblas_gemm_ex_get_solutions_by_type(handle,
                                                              arg.a_type,
                                                              arg.c_type,
                                                              arg.compute_type,
                                                              rocblas_gemm_flags_none,
                                                              nullptr,
                                                              &size_type));

    rocblas_int              size_large = size_type * 2;
    std::vector<rocblas_int> ary_type(size_large, 0);

    if(size_type >= 2)
    {
        // get subset of solutions
        rocblas_int size_small = size_type / 2;
        CHECK_ROCBLAS_ERROR(rocblas_gemm_ex_get_solutions_by_type(handle,
                                                                  arg.a_type,
                                                                  arg.c_type,
                                                                  arg.compute_type,
                                                                  rocblas_gemm_flags_none,
                                                                  ary_type.data(),
                                                                  &size_small));
        EXPECT_EQ(ary_type[size_small], 0);
    }

    if(size_type > 0)
    {
        // full set of solutions should be padded with 0
        CHECK_ROCBLAS_ERROR(rocblas_gemm_ex_get_solutions_by_type(handle,
                                                                  arg.a_type,
                                                                  arg.c_type,
                                                                  arg.compute_type,
                                                                  rocblas_gemm_flags_none,
                                                                  ary_type.data(),
                                                                  &size_large));
        EXPECT_EQ(ary_type[size_type], 0); // one past last index
        EXPECT_EQ(ary_type[size_large - 1], 0);
    }

    sorted_unique_solutions(ary_type);

    // Representative problems for the subset check
    struct problem
    {
        char        transA, transB;
        rocblas_int M, N, K;
    };
    const problem problems[] = {{'N', 'N', 250, 250, 250},
                                {'N', 'T', 250, 250, 250},
                                {'C', 'N', 250, 250, 250},
                                {'T', 'C', 250, 250, 250},
                                {'N', 'N', 1, 256, 256},
                                {'N', 'N', 256, 1, 256}};

    static constexpr rocblas_int batch_count = 3;

    Tc h_alpha_Tc = Tc(1);
    Tc h_beta_Tc  = Tc(1);

    for(const problem& p : problems)
    {
        SCOPED_TRACE(std::string("transA ") + p.transA + " transB " + p.transB + " M "
                     + std::to_string(p.M) + " N " + std::to_string(p.N) + " K "
                     + std::to_string(p.K));

        auto        transA = char2rocblas_operation(p.transA);
        auto        transB = char2rocblas_operation(p.transB);
        rocblas_int A_row  = transA == rocblas_operation_none ? p.M : p.K;
        rocblas_int A_col  = transA == rocblas_operation_none ? p.K : p.M;
        rocblas_int B_row  = transB == rocblas_operation_none ? p.K : p.N;
        rocblas_int B_col  = transB == rocblas_operation_none ? p.N : p.K;

        rocblas_stride stride_a = rocblas_stride(A_row) * A_col;
        rocblas_stride stride_b = rocblas_stride(B_row) * B_col;
        rocblas_stride stride_c = rocblas_stride(p.M) * p.N;

        DEVICE_MEMCHECK(
            device_strided_batch_matrix<Ti>, dA, (A_row, A_col, A_row, stride_a, batch_count));
        DEVICE_MEMCHECK(
            device_strided_batch_matrix<Ti>, dB, (B_row, B_col, B_row, stride_b, batch_count));
        DEVICE_MEMCHECK(
            device_strided_batch_matrix<To>, dC, (p.M, p.N, p.M, stride_c, batch_count));

        // D aliases C, as in the in-place get_solutions tests
        auto get_solutions = [&](rocblas_int* list_array, rocblas_int* list_size) {
            return rocblas_gemm_strided_batched_ex_get_solutions(handle,
                                                                 transA,
                                                                 transB,
                                                                 p.M,
                                                                 p.N,
                                                                 p.K,
                                                                 &h_alpha_Tc,
                                                                 dA,
                                                                 arg.a_type,
                                                                 A_row,
                                                                 stride_a,
                                                                 dB,
                                                                 arg.b_type,
                                                                 B_row,
                                                                 stride_b,
                                                                 &h_beta_Tc,
                                                                 dC,
                                                                 arg.c_type,
                                                                 p.M,
                                                                 stride_c,
                                                                 dC,
                                                                 arg.c_type,
                                                                 p.M,
                                                                 stride_c,
                                                                 batch_count,
                                                                 arg.compute_type,
                                                                 rocblas_gemm_algo_solution_index,
                                                                 rocblas_gemm_flags_none,
                                                                 list_array,
                                                                 list_size);
        };

        rocblas_int size;
        CHECK_ROCBLAS_ERROR(get_solutions(nullptr, &size));

        std::vector<rocblas_int> ary(size);
        if(size > 0)
        {
            CHECK_ROCBLAS_ERROR(get_solutions(ary.data(), &size));
        }
        sorted_unique_solutions(ary);

        bool ary_is_subset
            = std::includes(ary_type.begin(), ary_type.end(), ary.begin(), ary.end());
        EXPECT_TRUE(ary_is_subset);
    }
}
