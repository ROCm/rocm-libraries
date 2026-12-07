/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "testing_common.hpp"
#include "type_dispatch.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <rocblas/internal/rocblas_block_sizes.h>
#include <string>
#include <type_traits>

// Exported from librocblas but declared in no installed header. The flip that handles a
// negative incx exists only on this path, which rocblas_trsv_ex and its batched forms use;
// plain rocblas_trsv adjusts the offset instead and never reorders the caller's vector.
template <rocblas_int BLOCK, bool BATCHED, typename T, typename U, typename V>
rocblas_status rocblas_internal_trsv_inverse_template(rocblas_handle    handle,
                                                      rocblas_fill      uplo,
                                                      rocblas_operation transA,
                                                      rocblas_diagonal  diag,
                                                      rocblas_int       m,
                                                      U                 A,
                                                      rocblas_stride    offset_A,
                                                      rocblas_int       lda,
                                                      rocblas_stride    stride_A,
                                                      V                 B,
                                                      rocblas_stride    offset_B,
                                                      rocblas_int       incx,
                                                      rocblas_stride    stride_B,
                                                      rocblas_int       batch_count,
                                                      void*             x_temp,
                                                      void*             x_temparr,
                                                      void*             invA,
                                                      void*             invAarr,
                                                      U                 supplied_invA,
                                                      rocblas_int       supplied_invA_size,
                                                      rocblas_stride    offset_invA,
                                                      rocblas_stride    stride_invA);

namespace
{
    constexpr rocblas_int c_block = ROCBLAS_TRSV_EX_NB;

    // Sized as rocblas_internal_trsv_inverse_template_mem sizes them for one batch.
    size_t x_temp_elements(rocblas_int m)
    {
        size_t c_temp = size_t(m / c_block) * (c_block / 2) * (c_block / 2);
        if(m % c_block)
            c_temp = std::max(c_temp, size_t(ROCBLAS_TRTRI_NB) * c_block * 2);
        size_t x_temp = (m % c_block) ? size_t(m) : size_t(c_block);
        return std::max(x_temp, c_temp);
    }

    template <typename T>
    rocblas_status call_trsv_inverse(rocblas_handle    handle,
                                     rocblas_fill      uplo,
                                     rocblas_operation transA,
                                     rocblas_diagonal  diag,
                                     rocblas_int       m,
                                     const T*          dA,
                                     rocblas_int       lda,
                                     T*                dB,
                                     rocblas_int       incx,
                                     T*                x_temp,
                                     T*                invA,
                                     const T*          supplied_invA)
    {
        return rocblas_internal_trsv_inverse_template<c_block, false, T, const T*, T*>(
            handle,
            uplo,
            transA,
            diag,
            m,
            dA,
            0,
            lda,
            0,
            dB,
            0,
            incx,
            0,
            1,
            x_temp,
            nullptr,
            invA,
            nullptr,
            supplied_invA,
            supplied_invA ? c_block * m : 0,
            0,
            0);
    }

    template <typename T>
    struct trsv_inverse_problem
    {
        rocblas_fill      uplo;
        rocblas_operation transA;
        rocblas_diagonal  diag;
        rocblas_int       m;
        rocblas_int       lda;

        explicit trsv_inverse_problem(const Arguments& arg)
            : uplo(char2rocblas_fill(arg.uplo))
            , transA(char2rocblas_operation(arg.transA))
            , diag(char2rocblas_diagonal(arg.diag))
            , m(rocblas_int(arg.N))
            , lda(rocblas_int(arg.lda))
        {
        }
    };

    template <typename T>
    void init_triangular(const Arguments& arg, const trsv_inverse_problem<T>& p, host_matrix<T>& hA)
    {
        rocblas_init_matrix(hA,
                            arg,
                            rocblas_client_never_set_nan,
                            rocblas_client_diagonally_dominant_triangular_matrix,
                            true);
        if(p.diag == rocblas_diagonal_unit)
            make_unit_diagonal(p.uplo, (T*)hA, p.lda, p.m);
    }

    template <typename T>
    void testing_trsv_inverse_solve(const Arguments& arg)
    {
        const trsv_inverse_problem<T> p(arg);
        const rocblas_int             incx = rocblas_int(arg.incx);
        ASSERT_GT(p.m, 0);
        ASSERT_GE(p.lda, p.m);
        ASSERT_NE(incx, 0);

        rocblas_local_handle handle{arg};

        HOST_MEMCHECK(host_matrix<T>, hA, (p.m, p.m, p.lda));
        HOST_MEMCHECK(host_vector<T>, hx, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hb, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hres, (p.m, incx));

        DEVICE_MEMCHECK(device_matrix<T>, dA, (p.m, p.m, p.lda));
        DEVICE_MEMCHECK(device_vector<T>, dB, (p.m, incx));
        DEVICE_MEMCHECK(device_vector<T>, dx_temp, (x_temp_elements(p.m)));
        DEVICE_MEMCHECK(device_vector<T>, dinvA, (size_t(c_block) * p.m));

        init_triangular(arg, p, hA);
        rocblas_init_vector(hx, arg, rocblas_client_never_set_nan, false, true);
        hb = hx;
        ref_trmv<T>(p.uplo, p.transA, p.diag, p.m, hA, p.lda, hb, incx);

        CHECK_HIP_ERROR(dA.transfer_from(hA));

        const double eps = std::numeric_limits<real_t<T>>::epsilon();

        // The first solve inverts the diagonal blocks into dinvA; the second takes them as
        // the caller-supplied inverse, which skips trtri and starts at the flip.
        for(bool supplied : {false, true})
        {
            SCOPED_TRACE(supplied ? "supplied invA" : "computed invA");
            CHECK_HIP_ERROR(dB.transfer_from(hb));

            EXPECT_ROCBLAS_STATUS((call_trsv_inverse<T>(handle,
                                                        p.uplo,
                                                        p.transA,
                                                        p.diag,
                                                        p.m,
                                                        dA,
                                                        p.lda,
                                                        dB,
                                                        incx,
                                                        dx_temp,
                                                        dinvA,
                                                        supplied ? (const T*)dinvA : nullptr)),
                                  rocblas_status_success);

            CHECK_HIP_ERROR(hres.transfer_from(dB));
            double err = rocblas_abs(vector_norm_1<T>(p.m, incx, hx, hres));
            trsm_err_res_check<T>(err, p.m, 40, eps);
        }
    }

    bool is_trsv_inverse_function(const char* fn)
    {
        return !strcmp(fn, "trsv_inverse_solve");
    }

    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct trsv_inverse_testing : rocblas_test_invalid
    {
    };

    template <typename T>
    struct trsv_inverse_testing<
        T,
        std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>
                         || std::is_same_v<T, rocblas_float_complex>
                         || std::is_same_v<T, rocblas_double_complex>>> : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "trsv_inverse_solve"))
                testing_trsv_inverse_solve<T>(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    struct trsv_inverse : RocBLAS_Test<trsv_inverse, trsv_inverse_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<type_filter_functor>(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return is_trsv_inverse_function(arg.function);
        }

        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<trsv_inverse> name(arg.name);
            name << rocblas_datatype2string(arg.a_type) << '_' << (char)std::toupper(arg.uplo)
                 << (char)std::toupper(arg.transA) << (char)std::toupper(arg.diag) << '_' << arg.N
                 << '_' << arg.lda << '_' << arg.incx;
            return std::move(name);
        }
    };

    TEST_P(trsv_inverse, blas2)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<trsv_inverse_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsv_inverse);

} // namespace
