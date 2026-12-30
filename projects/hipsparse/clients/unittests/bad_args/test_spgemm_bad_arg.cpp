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

#include "hipsparse_local_descr.hpp"
#include "simple_test_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <string>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::expect_each_argument_checked;
    using hipsparse_simple_test::null_if;
    using hipsparse_simple_test::SmallSpMat;

    class SpgemmInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<int32_t>  d_row_ptr;
        DeviceBuffer<int32_t>  d_col_ind;
        DeviceBuffer<float>    d_val;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 2, 3, 6, 7}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 2, 3, 0, 1, 2, 1}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host({1.0f, -2.0f, 3.0f, 2.0f, -1.0f, 1.0f, 2.0f}));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(7, 1.0)));
        }
    };

    TEST_P(SpgemmInvalidArgs, DescrCreateNull)
    {
        ASSERT_EQ(hipsparseSpGEMM_createDescr(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(SpgemmInvalidArgs, DescrDestroyNull)
    {
        ASSERT_EQ(hipsparseSpGEMM_destroyDescr(nullptr), HIPSPARSE_STATUS_SUCCESS);
    }

    TEST_P(SpgemmInvalidArgs, WorkEstimation)
    {
        hipsparseLocalCsr         matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalCsr         matB(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalCsr         matC(4,
                               4,
                               0,
                               nullptr,
                               nullptr,
                               nullptr,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalSpGEMMDescr spgemmDescr;

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpGEMMAlg_t alg         = HIPSPARSE_SPGEMM_DEFAULT;

        // Null pointers
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(nullptr,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 nullptr,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 nullptr,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 nullptr,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 nullptr,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 nullptr,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 nullptr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 nullptr,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enums
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 static_cast<hipsparseOperation_t>(-1),
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 static_cast<hipDataType>(-1),
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 static_cast<hipsparseSpGEMMAlg_t>(-1),
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_8U,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_C_16F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgemmInvalidArgs, MismatchedTypes)
    {
        hipsparseLocalCsr         matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_f64.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_64F);
        hipsparseLocalCsr         matB(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalCsr         matC(4,
                               4,
                               0,
                               nullptr,
                               nullptr,
                               nullptr,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalSpGEMMDescr spgemmDescr;

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpGEMMAlg_t alg         = HIPSPARSE_SPGEMM_DEFAULT;

        ASSERT_EQ(hipsparseSpGEMM_workEstimation(handle,
                                                 op,
                                                 op,
                                                 &alpha,
                                                 matA,
                                                 matB,
                                                 &beta,
                                                 matC,
                                                 HIP_R_32F,
                                                 alg,
                                                 spgemmDescr,
                                                 &buffer_size,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgemmInvalidArgs, ComputeAndCopy)
    {
        DeviceBuffer<int32_t> d_row_ptr_C;
        ASSERT_HIP_SUCCESS(d_row_ptr_C.copy_from_host({0, 0, 0, 0, 0}));
        hipsparseLocalCsr         localA(4,
                                 4,
                                 7,
                                 d_row_ptr.data(),
                                 d_col_ind.data(),
                                 d_val.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalCsr         localC(4,
                                 4,
                                 0,
                                 d_row_ptr_C.data(),
                                 nullptr,
                                 nullptr,
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalSpGEMMDescr localDescr;
        hipsparseHandle_t         h           = handle;
        hipsparseSpMatDescr_t     A           = localA;
        hipsparseSpMatDescr_t     C           = localC;
        hipsparseSpGEMMDescr_t    descr       = localDescr;
        const auto                badOp       = static_cast<hipsparseOperation_t>(-1);
        const auto                op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const float               alpha       = 1.0f;
        const float               beta        = 0.0f;
        size_t                    buffer_size = 0;

        for(int bad = 0; bad < 12; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEMM_compute(null_if(bad == 0, h),
                                              bad == 1 ? badOp : op,
                                              bad == 2 ? badOp : op,
                                              null_if(bad == 3, &alpha),
                                              null_if(bad == 4, A),
                                              null_if(bad == 5, A),
                                              null_if(bad == 6, &beta),
                                              null_if(bad == 7, C),
                                              bad == 8 ? static_cast<hipDataType>(-1) : HIP_R_32F,
                                              bad == 9 ? static_cast<hipsparseSpGEMMAlg_t>(-1)
                                                       : HIPSPARSE_SPGEMM_DEFAULT,
                                              null_if(bad == 10, descr),
                                              null_if(bad == 11, &buffer_size),
                                              nullptr),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpGEMM_compute(h,
                                          op,
                                          op,
                                          &alpha,
                                          A,
                                          A,
                                          &beta,
                                          C,
                                          HIP_R_8U,
                                          HIPSPARSE_SPGEMM_DEFAULT,
                                          descr,
                                          &buffer_size,
                                          nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEMM_compute(h,
                                          op,
                                          op,
                                          &alpha,
                                          A,
                                          A,
                                          &beta,
                                          C,
                                          HIP_C_16F,
                                          HIPSPARSE_SPGEMM_DEFAULT,
                                          descr,
                                          &buffer_size,
                                          nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEMM_copy(null_if(bad == 0, h),
                                           bad == 1 ? badOp : op,
                                           bad == 2 ? badOp : op,
                                           null_if(bad == 3, &alpha),
                                           null_if(bad == 4, A),
                                           null_if(bad == 5, A),
                                           null_if(bad == 6, &beta),
                                           null_if(bad == 7, C),
                                           bad == 8 ? static_cast<hipDataType>(-1) : HIP_R_32F,
                                           bad == 9 ? static_cast<hipsparseSpGEMMAlg_t>(-1)
                                                    : HIPSPARSE_SPGEMM_DEFAULT,
                                           null_if(bad == 10, descr)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpGEMM_copy(
                      h, op, op, &alpha, A, A, &beta, C, HIP_R_8U, HIPSPARSE_SPGEMM_DEFAULT, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpGEMM_copy(
                h, op, op, &alpha, A, A, &beta, C, HIP_C_16F, HIPSPARSE_SPGEMM_DEFAULT, descr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);

        // The compute type must match the value type of C
        ASSERT_EQ(
            hipsparseSpGEMM_copy(
                h, op, op, &alpha, A, A, &beta, C, HIP_R_64F, HIPSPARSE_SPGEMM_DEFAULT, descr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgemmInvalidArgs, EachArgument)
    {
        SmallSpMat                A(HIPSPARSE_FORMAT_CSR);
        SmallSpMat                C(HIPSPARSE_FORMAT_CSR);
        hipsparseLocalSpGEMMDescr descr;
        DeviceBuffer<std::byte>   d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpGEMMAlg_t alg         = HIPSPARSE_SPGEMM_DEFAULT;

        // A null buffer requests the buffer size, so it is not an invalid argument
        expect_each_argument_checked("hipsparseSpGEMM_workEstimation",
                                     hipsparseSpGEMM_workEstimation,
                                     {12},
                                     handle,
                                     op,
                                     op,
                                     &alpha,
                                     A,
                                     A,
                                     &beta,
                                     C,
                                     HIP_R_32F,
                                     alg,
                                     descr,
                                     &buffer_size,
                                     d_buffer.data());
        expect_each_argument_checked("hipsparseSpGEMM_compute",
                                     hipsparseSpGEMM_compute,
                                     {12},
                                     handle,
                                     op,
                                     op,
                                     &alpha,
                                     A,
                                     A,
                                     &beta,
                                     C,
                                     HIP_R_32F,
                                     alg,
                                     descr,
                                     &buffer_size,
                                     d_buffer.data());
        expect_each_argument_checked("hipsparseSpGEMM_copy",
                                     hipsparseSpGEMM_copy,
                                     {},
                                     handle,
                                     op,
                                     op,
                                     &alpha,
                                     A,
                                     A,
                                     &beta,
                                     C,
                                     HIP_R_32F,
                                     alg,
                                     descr);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, SpgemmInvalidArgs, ::testing::Values(0));
} // namespace
