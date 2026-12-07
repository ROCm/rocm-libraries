/* ************************************************************************
 * Copyright (C) 2018-2023 Advanced Micro Devices, Inc. All rights reserved.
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

#define ROCBLAS_BETA_FEATURES_API
#include "rocblas_data.hpp"

#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "testing_gemm_batched_ex_get_solutions.hpp"
#include "testing_gemm_ex_get_solutions.hpp"
#include "testing_gemm_strided_batched_ex_get_solutions.hpp"
#include "type_dispatch.hpp"
#include <cctype>
#include <cstring>
#include <initializer_list>
#include <type_traits>

namespace
{
    // Types of GEMM tests
    enum get_solutions_test_type
    {
        GEMM_EX,
        GEMM_BATCHED_EX,
        GEMM_STRIDED_BATCHED_EX,
    };

    // ----------------------------------------------------------------------------
    // get_solutions testing template
    // ----------------------------------------------------------------------------
    // The first template parameter is a class template which determines which
    // combination of types applies to this test, and for those that do, instantiates
    // the test code based on the function named in the test Arguments. The second
    // template parameter is an enum which allows the different flavors of GEMM_EX to
    // be differentiated.
    //
    // The RocBLAS_Test base class takes this class (CRTP) and the first template
    // parameter as arguments, and provides common types such as type_filter_functor,
    // and derives from the Google Test parameterized base classes.
    //
    // This class defines functions for filtering the types and function names which
    // apply to this test, and for generating the suffix of the Google Test name
    // corresponding to each instance of this test.
    template <template <typename...> class FILTER, get_solutions_test_type GEMM_TYPE>
    struct get_solutions_test_template
        : RocBLAS_Test<get_solutions_test_template<FILTER, GEMM_TYPE>, FILTER>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_gemm_dispatch<get_solutions_test_template::template type_filter_functor>(
                arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            switch(GEMM_TYPE)
            {
#if(BUILD_WITH_TENSILE)
            case GEMM_EX:
                return !strcmp(arg.function, "gemm_ex_get_solutions");
            case GEMM_BATCHED_EX:
                return !strcmp(arg.function, "gemm_batched_ex_get_solutions");
            case GEMM_STRIDED_BATCHED_EX:
                return !strcmp(arg.function, "gemm_strided_batched_ex_get_solutions");
#endif
            }
            return false;
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<get_solutions_test_template> name(arg.name);
            name << rocblas_datatype2string(arg.a_type);

            constexpr bool isBatched
                = (GEMM_TYPE == GEMM_STRIDED_BATCHED_EX || GEMM_TYPE == GEMM_BATCHED_EX);

            name << rocblas_datatype2string(arg.b_type) << rocblas_datatype2string(arg.c_type)
                 << rocblas_datatype2string(arg.d_type)
                 << rocblas_datatype2string(arg.compute_type);

            name << '_' << (char)std::toupper(arg.transA) << (char)std::toupper(arg.transB);

            name << '_' << arg.M << '_' << arg.N << '_' << arg.K << '_' << arg.alpha << '_'
                 << arg.lda << '_' << arg.ldb << '_' << arg.beta << '_' << arg.ldc;

            name << '_' << arg.ldd;

            if(isBatched)
                name << '_' << arg.batch_count;

            if(GEMM_TYPE == GEMM_STRIDED_BATCHED_EX)
                name << '_' << arg.stride_a << '_' << arg.stride_b << '_' << arg.stride_c;

            if(arg.outofplace)
            {
                name << "_out";
            }

            if(arg.api == FORTRAN)
            {
                name << "_F";
            }

            return std::move(name);
        }
    };

#if(BUILD_WITH_TENSILE)
    TEST(gemm_ex_get_solutions_empty, returns_zero_count)
    {
        rocblas_local_handle handle;
        constexpr auto       type  = rocblas_datatype_f32_r;
        const float          alpha = 1.0f, beta = 0.0f;

        // All leading dimensions are valid even when a dimension or batch count is zero.
        for(int kind = 0; kind < 3; ++kind)
            for(int empty = 0; empty < (kind ? 3 : 2); ++empty)
                for(bool query_count : {true, false})
                {
                    const rocblas_int m       = empty == 0 ? 0 : 1;
                    const rocblas_int n       = empty == 1 ? 0 : 1;
                    const rocblas_int batches = empty == 2 ? 0 : 1;
                    rocblas_int       size    = query_count ? 123 : 1;
                    rocblas_int       index   = 456;
                    rocblas_int*      list    = query_count ? nullptr : &index;
                    rocblas_status    status;
                    if(kind == 0)
                        status = rocblas_gemm_ex_get_solutions(handle,
                                                               rocblas_operation_none,
                                                               rocblas_operation_none,
                                                               m,
                                                               n,
                                                               1,
                                                               &alpha,
                                                               nullptr,
                                                               type,
                                                               1,
                                                               nullptr,
                                                               type,
                                                               1,
                                                               &beta,
                                                               nullptr,
                                                               type,
                                                               1,
                                                               nullptr,
                                                               type,
                                                               1,
                                                               type,
                                                               rocblas_gemm_algo_standard,
                                                               0,
                                                               list,
                                                               &size);
                    else if(kind == 1)
                        status = rocblas_gemm_batched_ex_get_solutions(handle,
                                                                       rocblas_operation_none,
                                                                       rocblas_operation_none,
                                                                       m,
                                                                       n,
                                                                       1,
                                                                       &alpha,
                                                                       nullptr,
                                                                       type,
                                                                       1,
                                                                       nullptr,
                                                                       type,
                                                                       1,
                                                                       &beta,
                                                                       nullptr,
                                                                       type,
                                                                       1,
                                                                       nullptr,
                                                                       type,
                                                                       1,
                                                                       batches,
                                                                       type,
                                                                       rocblas_gemm_algo_standard,
                                                                       0,
                                                                       list,
                                                                       &size);
                    else
                        status = rocblas_gemm_strided_batched_ex_get_solutions(
                            handle,
                            rocblas_operation_none,
                            rocblas_operation_none,
                            m,
                            n,
                            1,
                            &alpha,
                            nullptr,
                            type,
                            1,
                            1,
                            nullptr,
                            type,
                            1,
                            1,
                            &beta,
                            nullptr,
                            type,
                            1,
                            1,
                            nullptr,
                            type,
                            1,
                            1,
                            batches,
                            type,
                            rocblas_gemm_algo_standard,
                            0,
                            list,
                            &size);
                    EXPECT_EQ(status, rocblas_status_success) << kind << ':' << empty;
                    EXPECT_EQ(size, query_count ? 0 : 1) << kind << ':' << empty;
                    EXPECT_EQ(index, 456) << kind << ':' << empty;
                }
    }

    // ----------------------------------------------------------------------------
    // gemm_ex
    // gemm_batched_ex
    // gemm_strided_batched_ex
    // ----------------------------------------------------------------------------

    // In the general case of <Ti, To, Tc>, these tests do not apply, and if this
    // functor is called, an internal error message is generated. When converted
    // to bool, this functor returns false.
    template <typename Ti, typename To = Ti, typename Tc = To, typename = void>
    struct get_solutions_testing : rocblas_test_invalid
    {
    };

    // When Ti != void, this test applies.
    // When converted to bool, this functor returns true.
    template <typename Ti, typename To, typename Tc>
    struct get_solutions_testing<
        Ti,
        To,
        Tc,
        std::enable_if_t<!std::is_same_v<Ti, void>
                         && !(std::is_same_v<Ti, Tc> && std::is_same_v<Ti, rocblas_bfloat16>)>>
        : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "gemm_ex_get_solutions"))
                testing_gemm_ex_get_solutions<Ti, To, Tc>(arg);
            else if(!strcmp(arg.function, "gemm_batched_ex_get_solutions"))
                testing_gemm_batched_ex_get_solutions<Ti, To, Tc>(arg);
            else if(!strcmp(arg.function, "gemm_strided_batched_ex_get_solutions"))
                testing_gemm_strided_batched_ex_get_solutions<Ti, To, Tc>(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    using gemm_ex_get_solutions = get_solutions_test_template<get_solutions_testing, GEMM_EX>;
    TEST_P(gemm_ex_get_solutions, blas3_tensile)
    {
        RUN_TEST_ON_THREADS_STREAMS(rocblas_gemm_dispatch<get_solutions_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(gemm_ex_get_solutions);

    using gemm_batched_ex_get_solutions
        = get_solutions_test_template<get_solutions_testing, GEMM_BATCHED_EX>;
    TEST_P(gemm_batched_ex_get_solutions, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_gemm_dispatch<get_solutions_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(gemm_batched_ex_get_solutions);

    using gemm_strided_batched_ex_get_solutions
        = get_solutions_test_template<get_solutions_testing, GEMM_STRIDED_BATCHED_EX>;
    TEST_P(gemm_strided_batched_ex_get_solutions, blas3_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_gemm_dispatch<get_solutions_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(gemm_strided_batched_ex_get_solutions);
#endif //  BUILD_WITH_TENSILE

    // The nonbatched entry point is available with Tensile or hipBLASLt; the batched
    // entry points above remain Tensile-only.
#if defined(BUILD_WITH_TENSILE) || defined(BUILD_WITH_HIPBLASLT)
    TEST(gemm_ex_get_solutions_empty, memory_size_query_leaves_count_untouched)
    {
        rocblas_local_handle handle;
        const rocblas_int    m = 0, n = 1, k = 1;
        const float          alpha = 1.0f, beta = 0.0f;
        const rocblas_half   alpha_half = {}, beta_half = {};

        for(bool hpa : {false, true})
        {
            rocblas_int sentinel = 123;
            ASSERT_EQ(rocblas_start_device_memory_size_query(handle), rocblas_status_success);
            rocblas_status status;
            if(hpa)
                status = rocblas_gemm_ex_get_solutions(handle,
                                                       rocblas_operation_none,
                                                       rocblas_operation_none,
                                                       m,
                                                       n,
                                                       k,
                                                       &alpha_half,
                                                       nullptr,
                                                       rocblas_datatype_f16_r,
                                                       1,
                                                       nullptr,
                                                       rocblas_datatype_f16_r,
                                                       1,
                                                       &beta_half,
                                                       nullptr,
                                                       rocblas_datatype_f16_r,
                                                       1,
                                                       nullptr,
                                                       rocblas_datatype_f16_r,
                                                       1,
                                                       rocblas_datatype_f32_r,
                                                       rocblas_gemm_algo_standard,
                                                       0,
                                                       nullptr,
                                                       &sentinel);
            else
                status = rocblas_gemm_ex_get_solutions(handle,
                                                       rocblas_operation_none,
                                                       rocblas_operation_none,
                                                       m,
                                                       n,
                                                       k,
                                                       &alpha,
                                                       nullptr,
                                                       rocblas_datatype_f32_r,
                                                       1,
                                                       nullptr,
                                                       rocblas_datatype_f32_r,
                                                       1,
                                                       &beta,
                                                       nullptr,
                                                       rocblas_datatype_f32_r,
                                                       1,
                                                       nullptr,
                                                       rocblas_datatype_f32_r,
                                                       1,
                                                       rocblas_datatype_f32_r,
                                                       rocblas_gemm_algo_standard,
                                                       0,
                                                       nullptr,
                                                       &sentinel);
            size_t unused_workspace_size = 0;
            ASSERT_EQ(rocblas_stop_device_memory_size_query(handle, &unused_workspace_size),
                      rocblas_status_success);
            EXPECT_EQ(status, rocblas_status_size_unchanged) << "hpa=" << hpa;
            EXPECT_EQ(sentinel, 123) << "hpa=" << hpa;
        }
    }

    TEST(gemm_ex_get_solutions_empty, error_precedence)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       type      = rocblas_datatype_f32_r;
        const auto           bad_trans = static_cast<rocblas_operation>(255);

        // Errors in the arguments take precedence over the zero-dimension quick return.
        rocblas_int    size   = 123;
        rocblas_status status = rocblas_gemm_ex_get_solutions(handle,
                                                              bad_trans,
                                                              rocblas_operation_none,
                                                              0,
                                                              1,
                                                              1,
                                                              &alpha,
                                                              nullptr,
                                                              type,
                                                              1,
                                                              nullptr,
                                                              type,
                                                              1,
                                                              &beta,
                                                              nullptr,
                                                              type,
                                                              1,
                                                              nullptr,
                                                              type,
                                                              1,
                                                              type,
                                                              rocblas_gemm_algo_standard,
                                                              0,
                                                              nullptr,
                                                              &size);
        EXPECT_EQ(status, rocblas_status_invalid_value);
        EXPECT_EQ(size, 123);

        size   = 123;
        status = rocblas_gemm_ex_get_solutions(handle,
                                               rocblas_operation_none,
                                               rocblas_operation_none,
                                               1,
                                               0,
                                               1,
                                               &alpha,
                                               nullptr,
                                               type,
                                               0,
                                               nullptr,
                                               type,
                                               1,
                                               &beta,
                                               nullptr,
                                               type,
                                               1,
                                               nullptr,
                                               type,
                                               1,
                                               type,
                                               rocblas_gemm_algo_standard,
                                               0,
                                               nullptr,
                                               &size);
        EXPECT_EQ(status, rocblas_status_invalid_size);
        EXPECT_EQ(size, 123);
    }

    TEST(gemm_ex_get_solutions_nonempty, k_zero_reaches_dispatch)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       f32 = rocblas_datatype_f32_r;
        constexpr auto       f64 = rocblas_datatype_f64_r;

        rocblas_int    size   = 123;
        rocblas_status status = rocblas_gemm_ex_get_solutions(handle,
                                                              rocblas_operation_none,
                                                              rocblas_operation_none,
                                                              1,
                                                              1,
                                                              0,
                                                              &alpha,
                                                              nullptr,
                                                              f32,
                                                              1,
                                                              nullptr,
                                                              f32,
                                                              1,
                                                              &beta,
                                                              nullptr,
                                                              f32,
                                                              1,
                                                              nullptr,
                                                              f32,
                                                              1,
                                                              f32,
                                                              rocblas_gemm_algo_standard,
                                                              0,
                                                              nullptr,
                                                              &size);
        EXPECT_EQ(status, rocblas_status_success);
        EXPECT_NE(size, 123);

        // An unsupported type combination must be rejected by the type dispatch, which
        // proves that k == 0 is not handled as an empty problem.
        size   = 123;
        status = rocblas_gemm_ex_get_solutions(handle,
                                               rocblas_operation_none,
                                               rocblas_operation_none,
                                               1,
                                               1,
                                               0,
                                               &alpha,
                                               nullptr,
                                               f32,
                                               1,
                                               nullptr,
                                               f64,
                                               1,
                                               &beta,
                                               nullptr,
                                               f32,
                                               1,
                                               nullptr,
                                               f32,
                                               1,
                                               f32,
                                               rocblas_gemm_algo_standard,
                                               0,
                                               nullptr,
                                               &size);
        EXPECT_EQ(status, rocblas_status_not_implemented);
        EXPECT_EQ(size, 123);

        // Pointer validation runs after the zero-dimension quick return, so a null beta
        // must still be rejected when only k is zero.
        size   = 123;
        status = rocblas_gemm_ex_get_solutions(handle,
                                               rocblas_operation_none,
                                               rocblas_operation_none,
                                               1,
                                               1,
                                               0,
                                               &alpha,
                                               nullptr,
                                               f32,
                                               1,
                                               nullptr,
                                               f32,
                                               1,
                                               nullptr,
                                               nullptr,
                                               f32,
                                               1,
                                               nullptr,
                                               f32,
                                               1,
                                               f32,
                                               rocblas_gemm_algo_standard,
                                               0,
                                               nullptr,
                                               &size);
        EXPECT_EQ(status, rocblas_status_invalid_pointer);
        EXPECT_EQ(size, 123);
    }
#endif // BUILD_WITH_TENSILE || BUILD_WITH_HIPBLASLT

} // namespace
