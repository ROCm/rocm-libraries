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

#include "blas3/common_trsm.hpp"
#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "testing_trsm_batched_ex.hpp"
#include "testing_trsm_ex.hpp"
#include "testing_trsm_strided_batched_ex.hpp"
#include "type_dispatch.hpp"
#include <algorithm>
#include <cctype>
#include <complex>
#include <cstring>
#include <type_traits>
#include <vector>

namespace
{
    // possible trsm test cases
    enum trsm_test_type
    {
        TRSM,
        TRSM_EX,
        TRSM_BATCHED,
        TRSM_BATCHED_EX,
        TRSM_STRIDED_BATCHED,
        TRSM_STRIDED_BATCHED_EX,
    };

    // trsm test template
    template <template <typename...> class FILTER, trsm_test_type TRSM_TYPE>
    struct trsm_template : RocBLAS_Test<trsm_template<FILTER, TRSM_TYPE>, FILTER>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<trsm_template::template type_filter_functor>(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            switch(TRSM_TYPE)
            {
            case TRSM:
                return !strcmp(arg.function, "trsm") || !strcmp(arg.function, "trsm_bad_arg")
                       || !strcmp(arg.function, "trsm_internal_interfaces");
            case TRSM_EX:
                return !strcmp(arg.function, "trsm_ex") || !strcmp(arg.function, "trsm_ex_bad_arg");
            case TRSM_BATCHED:
                return !strcmp(arg.function, "trsm_batched")
                       || !strcmp(arg.function, "trsm_batched_bad_arg")
                       || !strcmp(arg.function, "trsm_batched_internal_interfaces");
            case TRSM_BATCHED_EX:
                return !strcmp(arg.function, "trsm_batched_ex")
                       || !strcmp(arg.function, "trsm_batched_ex_bad_arg");
            case TRSM_STRIDED_BATCHED:
                return !strcmp(arg.function, "trsm_strided_batched")
                       || !strcmp(arg.function, "trsm_strided_batched_bad_arg");
            case TRSM_STRIDED_BATCHED_EX:
                return !strcmp(arg.function, "trsm_strided_batched_ex")
                       || !strcmp(arg.function, "trsm_strided_batched_ex_bad_arg");
            }
            return false;
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<trsm_template> name(arg.name);

            name << rocblas_datatype2string(arg.a_type);

            if(strstr(arg.function, "_bad_arg") != nullptr)
            {
                name << "_bad_arg";
            }
            else if(strstr(arg.function, "_internal_interfaces") != nullptr)
            {
                name << "_internal_interfaces";
            }
            else
            {
                name << '_' << (char)std::toupper(arg.side) << (char)std::toupper(arg.uplo)
                     << (char)std::toupper(arg.transA) << (char)std::toupper(arg.diag) << '_'
                     << arg.M << '_' << arg.N << '_' << arg.alpha << '_' << arg.lda << '_';

                if(TRSM_TYPE == TRSM_STRIDED_BATCHED || TRSM_TYPE == TRSM_STRIDED_BATCHED_EX)
                    name << arg.stride_a << '_';

                name << arg.ldb;

                if(TRSM_TYPE == TRSM_STRIDED_BATCHED || TRSM_TYPE == TRSM_STRIDED_BATCHED_EX)
                    name << '_' << arg.stride_b;
                if(TRSM_TYPE == TRSM_STRIDED_BATCHED || TRSM_TYPE == TRSM_STRIDED_BATCHED_EX
                   || TRSM_TYPE == TRSM_BATCHED || TRSM_TYPE == TRSM_BATCHED_EX)
                    name << '_' << arg.batch_count;
            }

            if(arg.api & c_API_64)
            {
                name << "_I64";
            }
            if(arg.api & c_API_FORTRAN)
            {
                name << "_F";
            }

            return std::move(name);
        }
    };

    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct trsm_testing : rocblas_test_invalid
    {
    };

    // When the condition in the second argument is satisfied, the type combination
    // is valid. When the condition is false, this specialization does not apply.
    template <typename T>
    struct trsm_testing<
        T,
        std::enable_if_t<
            std::is_same_v<
                T,
                float> || std::is_same_v<T, double> || std::is_same_v<T, rocblas_float_complex> || std::is_same_v<T, rocblas_double_complex>>>
        : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "trsm"))
                testing_trsm<T>(arg);
            else if(!strcmp(arg.function, "trsm_bad_arg"))
                testing_trsm_bad_arg<T>(arg);
            else if(!strcmp(arg.function, "trsm_internal_interfaces"))
                testing_trsm_internal_interfaces<T>(arg);
            else if(!strcmp(arg.function, "trsm_ex"))
                testing_trsm_ex<T>(arg);
            else if(!strcmp(arg.function, "trsm_ex_bad_arg"))
                testing_trsm_ex_bad_arg<T>(arg);
            else if(!strcmp(arg.function, "trsm_batched"))
                testing_trsm_batched<T>(arg);
            else if(!strcmp(arg.function, "trsm_batched_bad_arg"))
                testing_trsm_batched_bad_arg<T>(arg);
            else if(!strcmp(arg.function, "trsm_batched_internal_interfaces"))
                testing_trsm_batched_internal_interfaces<T>(arg);
            else if(!strcmp(arg.function, "trsm_batched_ex"))
                testing_trsm_batched_ex<T>(arg);
            else if(!strcmp(arg.function, "trsm_batched_ex_bad_arg"))
                testing_trsm_batched_ex_bad_arg<T>(arg);
            else if(!strcmp(arg.function, "trsm_strided_batched"))
                testing_trsm_strided_batched<T>(arg);
            else if(!strcmp(arg.function, "trsm_strided_batched_bad_arg"))
                testing_trsm_strided_batched_bad_arg<T>(arg);
            else if(!strcmp(arg.function, "trsm_strided_batched_ex"))
                testing_trsm_strided_batched_ex<T>(arg);
            else if(!strcmp(arg.function, "trsm_strided_batched_ex_bad_arg"))
                testing_trsm_strided_batched_ex_bad_arg<T>(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    using trsm = trsm_template<trsm_testing, TRSM>;
    TEST_P(trsm, blas3_tensile)
    {
        RUN_TEST_ON_THREADS_STREAMS(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm);

    using trsm_ex = trsm_template<trsm_testing, TRSM_EX>;
    TEST_P(trsm_ex, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_ex);

    using trsm_batched = trsm_template<trsm_testing, TRSM_BATCHED>;
    TEST_P(trsm_batched, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_batched);

    using trsm_batched_ex = trsm_template<trsm_testing, TRSM_BATCHED_EX>;
    TEST_P(trsm_batched_ex, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_batched_ex);

    using trsm_strided_batched = trsm_template<trsm_testing, TRSM_STRIDED_BATCHED>;
    TEST_P(trsm_strided_batched, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_strided_batched);

    using trsm_strided_batched_ex = trsm_template<trsm_testing, TRSM_STRIDED_BATCHED_EX>;
    TEST_P(trsm_strided_batched_ex, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(rocblas_simple_dispatch<trsm_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_strided_batched_ex);

    // rocblas_ctrsm / rocblas_ztrsm for side=L,R, uplo=U,L, transA=N,T,C and diag=N,U, checked
    // against a host reference solution computed in double precision.
    // A is triangular with a diagonal that has nonzero imaginary parts, so dividing by A[i,i] vs
    // conj(A[i,i]) (transA=C) gives very different results. For diag=U the stored diagonal must be
    // ignored (treated as 1).
    // side, uplo, transA, diag, M, N, lda, ldb and alpha come from the yaml.
    // With function trsm_conj_transpose_complex_diag_batched, batch_count different matrices A and B
    // are solved with rocblas_ctrsm_batched / rocblas_ztrsm_batched. These also reach the block
    // substitution kernels when N <= 32, batch_count >= 16 and M < 512 (side L), which the
    // non-batched sizes above do not.
    // For side=L the sizes reach rocblas_trsm_block_forward_substitution (op(A) lower triangular:
    // transA=N with uplo=L, transA=T/C with uplo=U) or rocblas_trsm_block_backward_substitution
    // (rocblas_trsm_kernels.hpp) when 32 < M <= 340, 32 < N <= 128 and not (M <= 64 && N <= 64).
    // M also selects the kernels' shared_mem_A path: A is copied to shared memory only if
    // (1024/M + M*M) * sizeof(T) fits in the max shared memory per block of the device, otherwise
    // A is read from global memory. With 64 KiB that is M <= 63 for double complex and M <= 90 for
    // single complex.

    // By default, this test does not apply to any types.
    template <typename, typename = void>
    struct testing_trsm_conj_transpose_complex_diag : rocblas_test_invalid
    {
    };

    template <typename T>
    struct testing_trsm_conj_transpose_complex_diag<
        T,
        std::enable_if_t<std::is_same_v<T, rocblas_float_complex>
                         || std::is_same_v<T, rocblas_double_complex>>> : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            // real type, host type, and the type used for the reference computation
            using R  = std::conditional_t<std::is_same_v<T, rocblas_float_complex>, float, double>;
            using Z  = std::complex<R>;
            using ZD = std::complex<double>;

            const char    side  = (char)std::toupper(arg.side);
            const char    uplo  = (char)std::toupper(arg.uplo);
            const char    trans = (char)std::toupper(arg.transA);
            const char    diag  = (char)std::toupper(arg.diag);
            const bool    unit  = diag == 'U';
            const bool    left  = side == 'L';
            const bool    upper = uplo == 'U';
            const int64_t M = arg.M, N = arg.N, lda = arg.lda, ldb = arg.ldb;
            const int64_t k = left ? M : N; // order of A
            ASSERT_GE(lda, k);
            ASSERT_GE(ldb, M);

            const bool batched = !strcmp(arg.function, "trsm_conj_transpose_complex_diag_batched");
            const int64_t nb   = batched ? arg.batch_count : 1;
            ASSERT_GT(nb, 0);
            const int64_t sizeA = lda * k, sizeB = ldb * N;

            // batch b of A is k x k triangular (the other triangle is zero), the batches differ
            std::vector<Z> hA(sizeA * nb, Z(0)), hB(sizeB * nb), hX(sizeB * nb);
            for(int64_t b = 0; b < nb; ++b)
            {
                Z* A = hA.data() + b * sizeA;
                Z* B = hB.data() + b * sizeB;
                for(int64_t j = 0; j < k; ++j)
                    for(int64_t i = upper ? 0 : j; i <= (upper ? j : k - 1); ++i)
                        A[i + j * lda] = i == j ? Z(R(i + 1 + b), R(i + 1 + b))
                                                : Z(R(double((i * 7 + j * 3 + b) % 11 - 5) * 1e-3),
                                                    R(double((i * 5 + j * 2 + b) % 13 - 6) * 1e-3));
                for(int64_t j = 0; j < N; ++j)
                    for(int64_t i = 0; i < M; ++i)
                        B[i + j * ldb] = Z(R(double((i * 3 + j + b) % 17 - 8) * 0.25),
                                           R(double((i + j * 5 + b) % 7 - 3)));
            }

            const T  alpha = arg.get_alpha<T>();
            const ZD alpha_ref(double(R(arg.alpha)), double(R(arg.alphai)));

            // op(A) is lower triangular for (L, N) and (U, T/C), upper for (U, N) and (L, T/C)
            const bool T_lower = (uplo == 'L') == (trans == 'N');

            std::vector<ZD> ref(sizeB * nb);
            for(int64_t b = 0; b < nb; ++b)
            {
                const Z* hAb = hA.data() + b * sizeA;
                const Z* hBb = hB.data() + b * sizeB;
                ZD*      X   = ref.data() + b * sizeB;

                // reference (in double): op(A)[i][j], op(A) = A, A^T or A^H
                auto opA = [&](int64_t i, int64_t j) -> ZD {
                    if(trans == 'N')
                        return ZD(hAb[i + j * lda]);
                    const ZD v = ZD(hAb[j + i * lda]);
                    return trans == 'C' ? std::conj(v) : v;
                };
                // diagonal of op(A): the stored diagonal is not referenced if diag=U
                auto opA_diag = [&](int64_t i) -> ZD { return unit ? ZD(1) : opA(i, i); };

                if(left)
                {
                    // op(A) X = alpha B, one column of B at a time
                    for(int64_t c = 0; c < N; ++c)
                        for(int64_t step = 0; step < M; ++step)
                        {
                            const int64_t i   = T_lower ? step : M - 1 - step;
                            const int64_t j0  = T_lower ? 0 : i + 1;
                            const int64_t j1  = T_lower ? i : M;
                            ZD            sum = alpha_ref * ZD(hBb[i + c * ldb]);
                            for(int64_t j = j0; j < j1; ++j)
                                sum -= opA(i, j) * X[j + c * ldb];
                            X[i + c * ldb] = sum / opA_diag(i);
                        }
                }
                else
                {
                    // X op(A) = alpha B, one row of B at a time
                    for(int64_t r = 0; r < M; ++r)
                        for(int64_t step = 0; step < N; ++step)
                        {
                            const int64_t c   = T_lower ? N - 1 - step : step;
                            const int64_t j0  = T_lower ? c + 1 : 0;
                            const int64_t j1  = T_lower ? N : c;
                            ZD            sum = alpha_ref * ZD(hBb[r + c * ldb]);
                            for(int64_t j = j0; j < j1; ++j)
                                sum -= X[r + j * ldb] * opA(j, c);
                            X[r + c * ldb] = sum / opA_diag(c);
                        }
                }
            }

            rocblas_handle handle;
            ASSERT_EQ(rocblas_create_handle(&handle), rocblas_status_success);
            T *dA = nullptr, *dB = nullptr;
            ASSERT_EQ(hipMalloc(&dA, sizeof(Z) * hA.size()), hipSuccess);
            ASSERT_EQ(hipMalloc(&dB, sizeof(Z) * hB.size()), hipSuccess);
            ASSERT_EQ(hipMemcpy(dA, hA.data(), sizeof(Z) * hA.size(), hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(dB, hB.data(), sizeof(Z) * hB.size(), hipMemcpyHostToDevice),
                      hipSuccess);

            // pointer arrays for the batched API
            T **dAarr = nullptr, **dBarr = nullptr;
            if(batched)
            {
                std::vector<T*> pA(nb), pB(nb);
                for(int64_t b = 0; b < nb; ++b)
                {
                    pA[b] = dA + b * sizeA;
                    pB[b] = dB + b * sizeB;
                }
                ASSERT_EQ(hipMalloc(&dAarr, sizeof(T*) * nb), hipSuccess);
                ASSERT_EQ(hipMalloc(&dBarr, sizeof(T*) * nb), hipSuccess);
                ASSERT_EQ(hipMemcpy(dAarr, pA.data(), sizeof(T*) * nb, hipMemcpyHostToDevice),
                          hipSuccess);
                ASSERT_EQ(hipMemcpy(dBarr, pB.data(), sizeof(T*) * nb, hipMemcpyHostToDevice),
                          hipSuccess);
            }

            const rocblas_side      rocblas_side_arg  = char2rocblas_side(side);
            const rocblas_fill      rocblas_fill_arg  = char2rocblas_fill(uplo);
            const rocblas_operation rocblas_trans_arg = char2rocblas_operation(trans);
            const rocblas_diagonal  rocblas_diag_arg  = char2rocblas_diagonal(diag);

            rocblas_status status;
            if constexpr(std::is_same_v<T, rocblas_float_complex>)
                status = batched ? rocblas_ctrsm_batched(handle,
                                                         rocblas_side_arg,
                                                         rocblas_fill_arg,
                                                         rocblas_trans_arg,
                                                         rocblas_diag_arg,
                                                         M,
                                                         N,
                                                         &alpha,
                                                         dAarr,
                                                         lda,
                                                         dBarr,
                                                         ldb,
                                                         nb)
                                 : rocblas_ctrsm(handle,
                                                 rocblas_side_arg,
                                                 rocblas_fill_arg,
                                                 rocblas_trans_arg,
                                                 rocblas_diag_arg,
                                                 M,
                                                 N,
                                                 &alpha,
                                                 dA,
                                                 lda,
                                                 dB,
                                                 ldb);
            else
                status = batched ? rocblas_ztrsm_batched(handle,
                                                         rocblas_side_arg,
                                                         rocblas_fill_arg,
                                                         rocblas_trans_arg,
                                                         rocblas_diag_arg,
                                                         M,
                                                         N,
                                                         &alpha,
                                                         dAarr,
                                                         lda,
                                                         dBarr,
                                                         ldb,
                                                         nb)
                                 : rocblas_ztrsm(handle,
                                                 rocblas_side_arg,
                                                 rocblas_fill_arg,
                                                 rocblas_trans_arg,
                                                 rocblas_diag_arg,
                                                 M,
                                                 N,
                                                 &alpha,
                                                 dA,
                                                 lda,
                                                 dB,
                                                 ldb);
            ASSERT_EQ(status, rocblas_status_success);
            ASSERT_EQ(hipMemcpy(hX.data(), dB, sizeof(Z) * hX.size(), hipMemcpyDeviceToHost),
                      hipSuccess);
            (void)hipFree(dA);
            (void)hipFree(dB);
            (void)hipFree(dAarr);
            (void)hipFree(dBarr);
            (void)rocblas_destroy_handle(handle);

            // compare the M x N part of every batch (the padding rows are untouched)
            double max_ref = 0, max_err = 0;
            for(int64_t b = 0; b < nb; ++b)
                for(int64_t c = 0; c < N; ++c)
                    for(int64_t i = 0; i < M; ++i)
                    {
                        const size_t idx = b * sizeB + i + c * ldb;
                        max_ref          = std::max(max_ref, std::abs(ref[idx]));
                        max_err          = std::max(max_err, std::abs(ZD(hX[idx]) - ref[idx]));
                    }
            const double tol = std::is_same_v<R, float> ? 1e-5 : 1e-10;
            EXPECT_LE(max_err, tol * max_ref);
        }
    };

    struct trsm_conj_transpose_complex_diag
        : RocBLAS_Test<trsm_conj_transpose_complex_diag, testing_trsm_conj_transpose_complex_diag>
    {
        static bool type_filter(const Arguments& arg)
        {
            return arg.a_type == rocblas_datatype_f32_c || arg.a_type == rocblas_datatype_f64_c;
        }

        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "trsm_conj_transpose_complex_diag")
                   || !strcmp(arg.function, "trsm_conj_transpose_complex_diag_batched");
        }

        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<trsm_conj_transpose_complex_diag> name(arg.name);

            name << rocblas_datatype2string(arg.a_type) << '_' << (char)std::toupper(arg.side)
                 << (char)std::toupper(arg.uplo) << (char)std::toupper(arg.transA)
                 << (char)std::toupper(arg.diag) << '_' << arg.M << '_' << arg.N << '_' << arg.lda
                 << '_' << arg.ldb << '_' << arg.alpha << '_' << arg.alphai;

            if(!strcmp(arg.function, "trsm_conj_transpose_complex_diag_batched"))
                name << '_' << arg.batch_count;

            return std::move(name);
        }
    };

    TEST_P(trsm_conj_transpose_complex_diag, blas3)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<testing_trsm_conj_transpose_complex_diag>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsm_conj_transpose_complex_diag);

} // namespace
