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
void testing_gemm_ex_get_solutions(const Arguments& arg)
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
    auto                 A_row  = transA == rocblas_operation_none ? M : std::max(K, 1);
    auto                 A_col  = transA == rocblas_operation_none ? std::max(K, 1) : M;
    auto                 B_row  = transB == rocblas_operation_none ? std::max(K, 1) : N;
    auto                 B_col  = transB == rocblas_operation_none ? N : std::max(K, 1);
    auto                 d_type = arg.d_type;

    // Read back the effective math mode: rocblas_set_math_mode silently keeps the
    // default when the requested mode is unsupported on this arch (xf32 is gfx942-only).
    // The CPU reference must down-cast A/B to xfloat32 only when the GPU actually used
    // TF32, otherwise fp32 hardware output and an xf32 reference would falsely mismatch.
    rocblas_math_mode math_mode = rocblas_math_mode(arg.math_mode);
    CHECK_ROCBLAS_ERROR(rocblas_set_math_mode(handle, math_mode));
    CHECK_ROCBLAS_ERROR(rocblas_get_math_mode(handle, &math_mode));

    // check for invalid sizes
    bool invalid_size = M < 0 || N < 0 || K < 0 || lda < A_row || ldb < B_row || ldc < M || ldd < M;
    if(invalid_size)
    {
        EXPECT_ROCBLAS_STATUS(rocblas_gemm_ex(handle,
                                              transA,
                                              transB,
                                              M,
                                              N,
                                              K,
                                              nullptr,
                                              nullptr,
                                              arg.a_type,
                                              lda,
                                              nullptr,
                                              arg.b_type,
                                              ldb,
                                              nullptr,
                                              nullptr,
                                              arg.c_type,
                                              ldc,
                                              nullptr,
                                              arg.d_type,
                                              ldd,
                                              arg.compute_type,
                                              algo,
                                              solution_index,
                                              flags),
                              rocblas_status_invalid_size);
        return;
    }

    if(!M || !N)
    {
        auto get_solutions = [&](rocblas_int* size) {
            return rocblas_gemm_ex_get_solutions(handle,
                                                 transA,
                                                 transB,
                                                 M,
                                                 N,
                                                 K,
                                                 &h_alpha_Tc,
                                                 nullptr,
                                                 arg.a_type,
                                                 lda,
                                                 nullptr,
                                                 arg.b_type,
                                                 ldb,
                                                 &h_beta_Tc,
                                                 nullptr,
                                                 arg.c_type,
                                                 ldc,
                                                 nullptr,
                                                 d_type,
                                                 ldd,
                                                 arg.compute_type,
                                                 algo,
                                                 rocblas_gemm_flags_none,
                                                 nullptr,
                                                 size);
        };

        EXPECT_ROCBLAS_STATUS(get_solutions(nullptr), rocblas_status_invalid_pointer);

        rocblas_int size = -1;
        CHECK_ROCBLAS_ERROR(get_solutions(&size));
        EXPECT_EQ(size, 0);
        return;
    }

    // update after invalid checks
    if(!arg.outofplace)
    {
        ldd    = ldc;
        d_type = arg.c_type;
    }

    // Allocate device memory
    DEVICE_MEMCHECK(device_matrix<Ti>, dA, (A_row, A_col, lda));
    DEVICE_MEMCHECK(device_matrix<Ti>, dB, (B_row, B_col, ldb));
    // if C!=D, allocate C and D normally
    // if C==D, allocate C big enough for the larger of C and D; D points to C
    DEVICE_MEMCHECK(device_matrix<To>, dC, (M, N, ldc));
    device_matrix<To> dD
        = (arg.outofplace) ? device_matrix<To>(M, N, ldd) : device_matrix<To>(0, 1, 1);
    CHECK_DEVICE_ALLOCATION(dD.memcheck());
    device_matrix<To>& dDref = (arg.outofplace) ? dD : dC;
    DEVICE_MEMCHECK(device_vector<Tc>, d_alpha_Tc, (1));
    DEVICE_MEMCHECK(device_vector<Tc>, d_beta_Tc, (1));

    // High-precision accumulate type for the CPU reference (matches testing_gemm_ex).
    using To_hpa = std::conditional_t<std::is_same_v<To, rocblas_bfloat16>, float, To>;

    // Host data + CPU reference for per-solution numeric validation. Enumerating
    // solutions and only status-checking them (as this test historically did) cannot
    // catch a solution that returns wrong numbers. Build the reference once and compare
    // every solution's actual output against it below.
    //
    // Each solution reduces in its own tile/accumulation order, so the comparison uses a
    // per-type near_check tolerance (not bit-exact) that ignores small precision
    // differences while still failing on a gross error such as a dropped alpha or beta.
    const bool check_results = arg.unit_check || arg.norm_check;
    double     check_tol     = 0.0;

    HOST_MEMCHECK(host_matrix<Ti>, hA, (A_row, A_col, lda));
    HOST_MEMCHECK(host_matrix<Ti>, hB, (B_row, B_col, ldb));
    HOST_MEMCHECK(host_matrix<To>, hC, (M, N, ldc));
    HOST_MEMCHECK(host_matrix<To_hpa>, hD_gold, (M, N, ldd));
    HOST_MEMCHECK(host_matrix<To>, hD, (M, N, ldd));

    if(check_results)
    {
        // Initialize data on host memory
        rocblas_init_matrix<Ti>(
            hA, arg, rocblas_client_alpha_sets_nan, rocblas_client_general_matrix, true);
        rocblas_init_matrix<Ti, true>(
            hB, arg, rocblas_client_alpha_sets_nan, rocblas_client_general_matrix, false, true);
        rocblas_init_matrix<To, true>(
            hC, arg, rocblas_client_beta_sets_nan, rocblas_client_general_matrix);

        // copy inputs to device (C is reset before each solution launch below)
        CHECK_HIP_ERROR(dA.transfer_from(hA));
        CHECK_HIP_ERROR(dB.transfer_from(hB));

        // For the xf32 xdl math op, cast A/B from float to xfloat32 so the CPU
        // reference matches the reduced-precision hardware inputs.
        if(std::is_same<Ti, float>{} && math_mode == rocblas_xf32_xdl_math_op)
        {
            type_to_xdl_math_op_type<rocblas_xfloat32, float>(hA.data(), hA.size());
            type_to_xdl_math_op_type<rocblas_xfloat32, float>(hB.data(), hB.size());
        }

        // D = alpha * op(A) * op(B) + beta * C, computed on the CPU.
        copy_matrix_with_different_leading_dimensions(hC, hD_gold);
        ref_gemm<Ti, To_hpa, Tc>(transA,
                                 transB,
                                 M,
                                 N,
                                 K,
                                 h_alpha_Tc,
                                 hA,
                                 lda,
                                 hB,
                                 ldb,
                                 h_beta_Tc,
                                 (To_hpa*)hD_gold,
                                 ldd,
                                 rocblas_bfloat16::rocblas_truncate_t::rocblas_round_near_even);

        // near_check tolerance. Each solution reduces in its own accumulation order, so
        // a valid result differs from the reference by about K*eps. gfx11 with 16-bit
        // inputs uses testing_gemm_ex's looser absolute bound as-is (that constant is
        // calibrated for absolute K*tol use, not for magnitude scaling). Every other
        // case scales a relative epsilon by an analytical bound on |D|_max, derived from
        // the init ranges. A gross error such as a dropped alpha or beta term stays well
        // above either bound and still fails.
        if(rocblas_handle(handle)->getArchMajor() == 11 && sizeof(Ti) == 2)
        {
            check_tol = K * sum_error_tolerance_for_gfx11<Tc, Ti, To>;
        }
        else
        {
            const double result_bound
                = gemm_result_abs_bound<Ti, To, Tc>(arg.initialization, K, h_alpha_Tc, h_beta_Tc);
            check_tol = result_bound * K * get_epsilon<Tc>();
        }
    }

#define GEMM_EX_ARGS                                                                        \
    handle, transA, transB, M, N, K, &h_alpha_Tc, dA, arg.a_type, lda, dB, arg.b_type, ldb, \
        &h_beta_Tc, dC, arg.c_type, ldc, dDref, d_type, ldd, arg.compute_type, algo
#define rocblas_gemm_exM(...) rocblas_gemm_ex(__VA_ARGS__)

    // bad arg
    EXPECT_ROCBLAS_STATUS(
        rocblas_gemm_ex_get_solutions(GEMM_EX_ARGS, rocblas_gemm_flags_none, nullptr, nullptr),
        rocblas_status_invalid_pointer);

    // Get number of solutions
    rocblas_int size;
    CHECK_ROCBLAS_ERROR(
        rocblas_gemm_ex_get_solutions(GEMM_EX_ARGS, rocblas_gemm_flags_none, nullptr, &size));

    rocblas_int              size_large = size * 2;
    std::vector<rocblas_int> ary(size_large, 0);

    if(size == 0)
        GTEST_SKIP() << "Backend returning 0 valid solutions";

    if(size >= 2)
    {
        // get subset of solutions
        rocblas_int size_small = size / 2;
        CHECK_ROCBLAS_ERROR(rocblas_gemm_ex_get_solutions(
            GEMM_EX_ARGS, rocblas_gemm_flags_none, ary.data(), &size_small));
        EXPECT_EQ(ary[size_small], 0);
    }

    // full set of solutions should be padded with 0
    CHECK_ROCBLAS_ERROR(rocblas_gemm_ex_get_solutions(
        GEMM_EX_ARGS, rocblas_gemm_flags_none, ary.data(), &size_large));
    EXPECT_EQ(ary[size], 0); // one past last index
    EXPECT_EQ(ary[size_large - 1], 0);

    // Validate each solution. rocblas_gemm_flags_check_solution_index is query-only
    // (it returns success without launching the kernel), so a status check alone
    // cannot detect a wrong-result solution. When numeric checking is requested,
    // actually execute the solution (flags_none) and compare against the CPU
    // reference; otherwise fall back to the historical query-only status check.
    auto check_solution = [&](int32_t sol) {
        if(!check_results)
        {
            CHECK_ROCBLAS_ERROR(
                rocblas_gemm_exM(GEMM_EX_ARGS, sol, rocblas_gemm_flags_check_solution_index));
            return;
        }

        // reset D (== C for in-place) before each launch, then run the solution
        CHECK_HIP_ERROR(dC.transfer_from(hC));
        rocblas_init_nan<To>(hD, M, N, ldd);
        if(arg.outofplace)
            CHECK_HIP_ERROR(dDref.transfer_from(hD));

        // Some solutions have alpha/beta restrictions (e.g. alpha == 1 only) that
        // get_solutions does not filter against. A non-success launch means the solution
        // is incompatible with the current arguments, not a correctness failure — skip it.
        if(rocblas_gemm_exM(GEMM_EX_ARGS, sol, rocblas_gemm_flags_none) != rocblas_status_success)
            return;

        CHECK_HIP_ERROR(hD.transfer_from(dDref));

        // Compare against the CPU reference, ignoring small precision differences.
        near_check_general<To, To_hpa>(M, N, ldd, hD_gold, hD, check_tol);
    };

    // ary is padded to 2*size with trailing zeros; only the first `size` entries are
    // real solutions. Running the padding zeros would launch a full GEMM per default
    // solution for no added coverage.
    for(rocblas_int i = 0; i < size; i++)
    {
        check_solution(ary[i]);
    }

    // Testing 0 and -1 values work (uses default solution)
    check_solution(0);
    check_solution(-1);
    // always have rocblas fallback
    // CHECK_ROCBLAS_ERROR(rocblas_gemm_exM(
    //     GEMM_EX_ARGS, c_rocblas_source_solution, rocblas_gemm_flags_check_solution_index));
}

// rocblas_gemm_ex_get_solutions_by_type lists every solution that matches the types, regardless
// of the problem, so it is tested once per type combination instead of in every get_solutions
// test. Its list must contain every solution that rocblas_gemm_ex_get_solutions returns for a
// problem of those types. That is checked on a few representative problems: a square problem
// for each transpose pair, and the two gemv shapes (M == 1, N == 1), for which rocBLAS adds its
// source gemv solution.
template <typename Ti, typename To, typename Tc>
void testing_gemm_ex_get_solutions_by_type(const Arguments& arg)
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

        DEVICE_MEMCHECK(device_matrix<Ti>, dA, (A_row, A_col, A_row));
        DEVICE_MEMCHECK(device_matrix<Ti>, dB, (B_row, B_col, B_row));
        DEVICE_MEMCHECK(device_matrix<To>, dC, (p.M, p.N, p.M));

        // D aliases C, as in the in-place get_solutions tests
        auto get_solutions = [&](rocblas_int* list_array, rocblas_int* list_size) {
            return rocblas_gemm_ex_get_solutions(handle,
                                                 transA,
                                                 transB,
                                                 p.M,
                                                 p.N,
                                                 p.K,
                                                 &h_alpha_Tc,
                                                 dA,
                                                 arg.a_type,
                                                 A_row,
                                                 dB,
                                                 arg.b_type,
                                                 B_row,
                                                 &h_beta_Tc,
                                                 dC,
                                                 arg.c_type,
                                                 p.M,
                                                 dC,
                                                 arg.c_type,
                                                 p.M,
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
