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

// Contract tests for the *_get_solutions entry points on empty problems. This
// translation unit is registered whenever Tensile or hipBLASLt is enabled; the
// nonbatched entry point exists with either backend, while the batched entry
// points remain Tensile-only (see the guards below).

#define ROCBLAS_BETA_FEATURES_API
#include "rocblas_test.hpp"

#include "client_utility.hpp"
#include "device_vector.hpp"

#include <initializer_list>

#if defined(BUILD_WITH_TENSILE) || defined(BUILD_WITH_HIPBLASLT)
namespace
{
    TEST(gemm_ex_get_solutions_empty, nonbatched_count_and_fill)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       type = rocblas_datatype_f32_r;

        for(int empty = 0; empty < 2; ++empty)
            for(bool query_count : {true, false})
            {
                const rocblas_int    m     = empty == 0 ? 0 : 1;
                const rocblas_int    n     = empty == 1 ? 0 : 1;
                rocblas_int          size  = query_count ? 123 : 1;
                rocblas_int          index = 456;
                rocblas_int*         list  = query_count ? nullptr : &index;
                const rocblas_status status
                    = rocblas_gemm_ex_get_solutions(handle,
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
                EXPECT_EQ(status, rocblas_status_success) << empty << ':' << query_count;
                EXPECT_EQ(size, query_count ? 0 : 1) << empty << ':' << query_count;
                EXPECT_EQ(index, 456) << empty << ':' << query_count;
            }
    }

    TEST(gemm_ex_get_solutions_empty, memory_size_query_leaves_count_untouched)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       f16 = rocblas_datatype_f16_r, f32 = rocblas_datatype_f32_r;

        // A device memory size query returns rocblas_status_size_unchanged before the
        // count is assigned, on the non-HPA early return as well as on the validated
        // HPA path, so the count output must be left untouched.
        auto expect_query_untouched = [&](auto&& call, const char* label) {
            rocblas_int sentinel = 123;
            EXPECT_EQ(rocblas_start_device_memory_size_query(handle), rocblas_status_success)
                << label;
            const rocblas_status status         = call(&sentinel);
            size_t               workspace_size = 123;
            EXPECT_EQ(rocblas_stop_device_memory_size_query(handle, &workspace_size),
                      rocblas_status_success)
                << label;
            EXPECT_EQ(status, rocblas_status_size_unchanged) << label;
            EXPECT_EQ(sentinel, 123) << label;
        };

        for(bool hpa : {false, true})
            expect_query_untouched(
                [&](rocblas_int* count) {
                    return hpa ? rocblas_gemm_ex_get_solutions(handle,
                                                               rocblas_operation_none,
                                                               rocblas_operation_none,
                                                               0,
                                                               1,
                                                               1,
                                                               &alpha,
                                                               nullptr,
                                                               f16,
                                                               1,
                                                               nullptr,
                                                               f16,
                                                               1,
                                                               &beta,
                                                               nullptr,
                                                               f16,
                                                               1,
                                                               nullptr,
                                                               f16,
                                                               1,
                                                               f32,
                                                               rocblas_gemm_algo_standard,
                                                               0,
                                                               nullptr,
                                                               count)
                               : rocblas_gemm_ex_get_solutions(handle,
                                                               rocblas_operation_none,
                                                               rocblas_operation_none,
                                                               0,
                                                               1,
                                                               1,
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
                                                               count);
                },
                hpa ? "hpa" : "non-hpa");

#ifdef BUILD_WITH_TENSILE
        expect_query_untouched(
            [&](rocblas_int* count) {
                return rocblas_gemm_batched_ex_get_solutions(handle,
                                                             rocblas_operation_none,
                                                             rocblas_operation_none,
                                                             0,
                                                             1,
                                                             1,
                                                             &alpha,
                                                             nullptr,
                                                             f16,
                                                             1,
                                                             nullptr,
                                                             f16,
                                                             1,
                                                             &beta,
                                                             nullptr,
                                                             f16,
                                                             1,
                                                             nullptr,
                                                             f16,
                                                             1,
                                                             1,
                                                             f32,
                                                             rocblas_gemm_algo_standard,
                                                             0,
                                                             nullptr,
                                                             count);
            },
            "batched hpa");

        expect_query_untouched(
            [&](rocblas_int* count) {
                return rocblas_gemm_strided_batched_ex_get_solutions(handle,
                                                                     rocblas_operation_none,
                                                                     rocblas_operation_none,
                                                                     0,
                                                                     1,
                                                                     1,
                                                                     &alpha,
                                                                     nullptr,
                                                                     f16,
                                                                     1,
                                                                     1,
                                                                     nullptr,
                                                                     f16,
                                                                     1,
                                                                     1,
                                                                     &beta,
                                                                     nullptr,
                                                                     f16,
                                                                     1,
                                                                     1,
                                                                     nullptr,
                                                                     f16,
                                                                     1,
                                                                     1,
                                                                     1,
                                                                     f32,
                                                                     rocblas_gemm_algo_standard,
                                                                     0,
                                                                     nullptr,
                                                                     count);
            },
            "strided-batched hpa");
#endif
    }

    TEST(gemm_ex_get_solutions_empty, error_precedence)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       type      = rocblas_datatype_f32_r;
        const auto           bad_trans = static_cast<rocblas_operation>(255);

        // Argument errors take precedence over the zero-dimension quick return, and the
        // count output must not be written on error.
        auto expect_error = [&](rocblas_status    expected,
                                int               m,
                                int               n,
                                int               k,
                                rocblas_int       lda,
                                rocblas_operation trans_a,
                                rocblas_operation trans_b,
                                const char*       label) {
            rocblas_int size   = -1;
            auto        status = rocblas_gemm_ex_get_solutions(handle,
                                                        trans_a,
                                                        trans_b,
                                                        m,
                                                        n,
                                                        k,
                                                        &alpha,
                                                        nullptr,
                                                        type,
                                                        lda,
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
            EXPECT_EQ(status, expected) << label;
            EXPECT_EQ(size, -1) << label;
        };

        expect_error(rocblas_status_invalid_value,
                     0,
                     1,
                     1,
                     1,
                     bad_trans,
                     rocblas_operation_none,
                     "invalid transA");
        expect_error(rocblas_status_invalid_value,
                     0,
                     1,
                     1,
                     1,
                     rocblas_operation_none,
                     bad_trans,
                     "invalid transB");
        expect_error(rocblas_status_invalid_size,
                     0,
                     1,
                     -1,
                     1,
                     rocblas_operation_none,
                     rocblas_operation_none,
                     "negative k");
        expect_error(rocblas_status_invalid_size,
                     1,
                     0,
                     1,
                     0,
                     rocblas_operation_none,
                     rocblas_operation_none,
                     "invalid lda");

        // A null list_size is safe on the empty success path.
        const rocblas_status status = rocblas_gemm_ex_get_solutions(handle,
                                                                    rocblas_operation_none,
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
                                                                    nullptr);
        EXPECT_EQ(status, rocblas_status_success);
    }

    TEST(gemm_ex_get_solutions_nonempty, k_zero_reaches_dispatch)
    {
        rocblas_local_handle handle;
        const float          alpha = 1.0f, beta = 0.0f;
        constexpr auto       f32 = rocblas_datatype_f32_r, f64 = rocblas_datatype_f64_r;

        // Valid device buffers: the downstream problem construction may require
        // non-null matrix pointers even though k == 0 never reads them.
        device_vector<float> dA(1), dB(1), dC(1), dD(1);

        auto call = [&](rocblas_datatype a_type,
                        rocblas_datatype b_type,
                        const void*      beta_ptr,
                        rocblas_int*     size) {
            return rocblas_gemm_ex_get_solutions(handle,
                                                 rocblas_operation_none,
                                                 rocblas_operation_none,
                                                 1,
                                                 1,
                                                 0,
                                                 &alpha,
                                                 dA,
                                                 a_type,
                                                 1,
                                                 dB,
                                                 b_type,
                                                 1,
                                                 beta_ptr,
                                                 dC,
                                                 f32,
                                                 1,
                                                 dD,
                                                 f32,
                                                 1,
                                                 f32,
                                                 rocblas_gemm_algo_standard,
                                                 0,
                                                 nullptr,
                                                 size);
        };

        rocblas_int    size   = -1;
        rocblas_status status = call(f32, f32, &beta, &size);
        EXPECT_EQ(status, rocblas_status_success);
        EXPECT_GE(size, 0);

        // An unsupported type combination must be rejected by the type dispatch, which
        // proves that k == 0 is not handled as an empty problem.
        size   = -1;
        status = call(f32, f64, &beta, &size);
        EXPECT_EQ(status, rocblas_status_not_implemented);
        EXPECT_EQ(size, -1);

        // Pointer validation runs after the zero-dimension quick return, so a null beta
        // must still be rejected when only k is zero.
        size   = -1;
        status = call(f32, f32, nullptr, &size);
        EXPECT_EQ(status, rocblas_status_invalid_pointer);
        EXPECT_EQ(size, -1);
    }
} // namespace
#endif // BUILD_WITH_TENSILE || BUILD_WITH_HIPBLASLT
