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

    class SpgemmReuseInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<int32_t>  d_row_ptr;
        DeviceBuffer<int32_t>  d_col_ind;
        DeviceBuffer<float>    d_val;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 2, 3, 6, 7}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 2, 3, 0, 1, 2, 1}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host({1.0f, -2.0f, 3.0f, 2.0f, -1.0f, 1.0f, 2.0f}));
        }
    };

    TEST_P(SpgemmReuseInvalidArgs, WorkEstimationAndCompute)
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

        // workEstimation null pointers
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      nullptr, op, op, matA, matB, matC, alg, spgemmDescr, &buffer_size, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      handle, op, op, nullptr, matB, matC, alg, spgemmDescr, &buffer_size, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      handle, op, op, matA, nullptr, matC, alg, spgemmDescr, &buffer_size, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      handle, op, op, matA, matB, nullptr, alg, spgemmDescr, &buffer_size, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      handle, op, op, matA, matB, matC, alg, nullptr, &buffer_size, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      handle, op, op, matA, matB, matC, alg, spgemmDescr, nullptr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // workEstimation invalid enums
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(handle,
                                                      static_cast<hipsparseOperation_t>(-1),
                                                      op,
                                                      matA,
                                                      matB,
                                                      matC,
                                                      alg,
                                                      spgemmDescr,
                                                      &buffer_size,
                                                      nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(handle,
                                                      op,
                                                      op,
                                                      matA,
                                                      matB,
                                                      matC,
                                                      static_cast<hipsparseSpGEMMAlg_t>(-1),
                                                      spgemmDescr,
                                                      &buffer_size,
                                                      nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // compute null pointers / invalid enums / unsupported compute types
        ASSERT_EQ(
            hipsparseSpGEMMreuse_compute(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, spgemmDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpGEMMreuse_compute(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, spgemmDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpGEMMreuse_compute(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, spgemmDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEMMreuse_compute(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_8U, alg, spgemmDescr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEMMreuse_compute(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_C_16F, alg, spgemmDescr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgemmReuseInvalidArgs, NnzAndCopy)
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
        hipsparseHandle_t         h     = handle;
        hipsparseSpMatDescr_t     A     = localA;
        hipsparseSpMatDescr_t     C     = localC;
        hipsparseSpGEMMDescr_t    descr = localDescr;
        const auto                badOp = static_cast<hipsparseOperation_t>(-1);
        const auto                op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        size_t                    size2 = 0;
        size_t                    size3 = 0;
        size_t                    size4 = 0;
        size_t                    size5 = 0;
        DeviceBuffer<std::byte>   d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEMMreuse_nnz(null_if(bad == 0, h),
                                               bad == 1 ? badOp : op,
                                               bad == 2 ? badOp : op,
                                               null_if(bad == 3, A),
                                               null_if(bad == 4, A),
                                               null_if(bad == 5, C),
                                               bad == 6 ? static_cast<hipsparseSpGEMMAlg_t>(-1)
                                                        : HIPSPARSE_SPGEMM_DEFAULT,
                                               null_if(bad == 7, descr),
                                               null_if(bad == 8, &size2),
                                               nullptr,
                                               null_if(bad == 9, &size3),
                                               nullptr,
                                               null_if(bad == 10, &size4),
                                               nullptr),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        // The external buffers must be either all null or all non-null
        for(int bad = 0; bad < 3; ++bad)
        {
            SCOPED_TRACE("null buffer index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEMMreuse_nnz(h,
                                               op,
                                               op,
                                               A,
                                               A,
                                               C,
                                               HIPSPARSE_SPGEMM_DEFAULT,
                                               descr,
                                               &size2,
                                               null_if(bad == 0, d_buffer.data()),
                                               &size3,
                                               null_if(bad == 1, d_buffer.data()),
                                               &size4,
                                               null_if(bad == 2, d_buffer.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 9; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEMMreuse_copy(null_if(bad == 0, h),
                                                bad == 1 ? badOp : op,
                                                bad == 2 ? badOp : op,
                                                null_if(bad == 3, A),
                                                null_if(bad == 4, A),
                                                null_if(bad == 5, C),
                                                bad == 6 ? static_cast<hipsparseSpGEMMAlg_t>(-1)
                                                         : HIPSPARSE_SPGEMM_DEFAULT,
                                                null_if(bad == 7, descr),
                                                null_if(bad == 8, &size5),
                                                nullptr),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    TEST_P(SpgemmReuseInvalidArgs, EachArgument)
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
        expect_each_argument_checked("hipsparseSpGEMMreuse_workEstimation",
                                     hipsparseSpGEMMreuse_workEstimation,
                                     {9},
                                     handle,
                                     op,
                                     op,
                                     A,
                                     A,
                                     C,
                                     alg,
                                     descr,
                                     &buffer_size,
                                     d_buffer.data());
        expect_each_argument_checked("hipsparseSpGEMMreuse_compute",
                                     hipsparseSpGEMMreuse_compute,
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
        expect_each_argument_checked("hipsparseSpGEMMreuse_copy",
                                     hipsparseSpGEMMreuse_copy,
                                     {9},
                                     handle,
                                     op,
                                     op,
                                     A,
                                     A,
                                     C,
                                     alg,
                                     descr,
                                     &buffer_size,
                                     d_buffer.data());
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, SpgemmReuseInvalidArgs, ::testing::Values(0));
} // namespace
