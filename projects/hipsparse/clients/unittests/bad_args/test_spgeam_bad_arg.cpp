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
    using hipsparse_simple_test::null_if;
    using hipsparse_simple_test::SmallSpMat;

    class SpgeamInvalidArgs : public ::testing::TestWithParam<int>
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

    TEST_P(SpgeamInvalidArgs, DescrCreateDestroy)
    {
        ASSERT_EQ(hipsparseSpGEAM_createDescr(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_destroyDescr(nullptr), HIPSPARSE_STATUS_SUCCESS);
    }

    TEST_P(SpgeamInvalidArgs, BufferSize)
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
        hipsparseLocalSpGEAMDescr spgeamDescr;

        const float                alpha       = 1.0f;
        const float                beta        = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpGEAMAlg_t alg         = HIPSPARSE_SPGEAM_ALG1;

        // Null pointers
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(nullptr,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             nullptr,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             nullptr,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             nullptr,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             nullptr,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             nullptr,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             nullptr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enums
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             static_cast<hipsparseOperation_t>(-1),
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             static_cast<hipDataType>(-1),
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_32F,
                                             static_cast<hipsparseSpGEAMAlg_t>(-1),
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_R_8U,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             op,
                                             &alpha,
                                             matA,
                                             &beta,
                                             matB,
                                             matC,
                                             HIP_C_16F,
                                             alg,
                                             spgeamDescr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgeamInvalidArgs, NnzAndCompute)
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
        hipsparseLocalSpGEAMDescr localDescr;
        hipsparseHandle_t         h           = handle;
        hipsparseSpMatDescr_t     A           = localA;
        hipsparseSpMatDescr_t     C           = localC;
        hipsparseSpGEAMDescr_t    descr       = localDescr;
        const auto                badOp       = static_cast<hipsparseOperation_t>(-1);
        const auto                op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const float               alpha       = 1.0f;
        const float               beta        = 1.0f;
        size_t                    buffer_size = 0;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpGEAM_bufferSize(h,
                                                            op,
                                                            op,
                                                            &alpha,
                                                            A,
                                                            &beta,
                                                            A,
                                                            C,
                                                            HIP_R_32F,
                                                            HIPSPARSE_SPGEAM_ALG1,
                                                            descr,
                                                            &buffer_size));
        ASSERT_GT(buffer_size, 0);
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size));

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEAM_nnz(null_if(bad == 0, h),
                                          bad == 1 ? badOp : op,
                                          bad == 2 ? badOp : op,
                                          null_if(bad == 3, &alpha),
                                          null_if(bad == 4, A),
                                          null_if(bad == 5, &beta),
                                          null_if(bad == 6, A),
                                          null_if(bad == 7, C),
                                          bad == 8 ? static_cast<hipDataType>(-1) : HIP_R_32F,
                                          bad == 9 ? static_cast<hipsparseSpGEAMAlg_t>(-1)
                                                   : HIPSPARSE_SPGEAM_ALG1,
                                          null_if(bad == 10, descr),
                                          d_buffer.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpGEAM_nnz(h,
                                      op,
                                      op,
                                      &alpha,
                                      A,
                                      &beta,
                                      A,
                                      C,
                                      HIP_R_8U,
                                      HIPSPARSE_SPGEAM_ALG1,
                                      descr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEAM_nnz(h,
                                      op,
                                      op,
                                      &alpha,
                                      A,
                                      &beta,
                                      A,
                                      C,
                                      HIP_C_16F,
                                      HIPSPARSE_SPGEAM_ALG1,
                                      descr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpGEAM(null_if(bad == 0, h),
                                      bad == 1 ? badOp : op,
                                      bad == 2 ? badOp : op,
                                      null_if(bad == 3, &alpha),
                                      null_if(bad == 4, A),
                                      null_if(bad == 5, &beta),
                                      null_if(bad == 6, A),
                                      null_if(bad == 7, C),
                                      bad == 8 ? static_cast<hipDataType>(-1) : HIP_R_32F,
                                      bad == 9 ? static_cast<hipsparseSpGEAMAlg_t>(-1)
                                               : HIPSPARSE_SPGEAM_ALG1,
                                      null_if(bad == 10, descr),
                                      d_buffer.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpGEAM(h,
                                  op,
                                  op,
                                  &alpha,
                                  A,
                                  &beta,
                                  A,
                                  C,
                                  HIP_R_8U,
                                  HIPSPARSE_SPGEAM_ALG1,
                                  descr,
                                  d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEAM(h,
                                  op,
                                  op,
                                  &alpha,
                                  A,
                                  &beta,
                                  A,
                                  C,
                                  HIP_C_16F,
                                  HIPSPARSE_SPGEAM_ALG1,
                                  descr,
                                  d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpgeamInvalidArgs, Unsupported)
    {
        SmallSpMat                csr(HIPSPARSE_FORMAT_CSR);
        SmallSpMat                coo(HIPSPARSE_FORMAT_COO);
        SmallSpMat                csrC(HIPSPARSE_FORMAT_CSR);
        hipsparseLocalSpGEAMDescr descr;
        DeviceBuffer<std::byte>   d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));

        const float                alpha       = 1.0f;
        const float                beta        = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseOperation_t trans       = HIPSPARSE_OPERATION_TRANSPOSE;
        const hipsparseSpGEAMAlg_t alg         = HIPSPARSE_SPGEAM_ALG1;

        // Only non-transposed CSR matrices are supported
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             trans,
                                             op,
                                             &alpha,
                                             csr,
                                             &beta,
                                             csr,
                                             csrC,
                                             HIP_R_32F,
                                             alg,
                                             descr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEAM_bufferSize(handle,
                                             op,
                                             trans,
                                             &alpha,
                                             csr,
                                             &beta,
                                             csr,
                                             csrC,
                                             HIP_R_32F,
                                             alg,
                                             descr,
                                             &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpGEAM_bufferSize(
                handle, op, op, &alpha, coo, &beta, csr, csrC, HIP_R_32F, alg, descr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);

        // Half precision matrices with a matching compute type
        hipsparseLocalCsr half(4,
                               4,
                               7,
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_16F);
        hipsparseLocalCsr halfC(4,
                                4,
                                7,
                                d_row_ptr.data(),
                                d_col_ind.data(),
                                d_val.data(),
                                HIPSPARSE_INDEX_32I,
                                HIPSPARSE_INDEX_32I,
                                HIPSPARSE_INDEX_BASE_ZERO,
                                HIP_R_16F);
        ASSERT_EQ(hipsparseSpGEAM_nnz(handle,
                                      op,
                                      op,
                                      &alpha,
                                      half,
                                      &beta,
                                      half,
                                      halfC,
                                      HIP_R_16F,
                                      alg,
                                      descr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpGEAM(handle,
                                  op,
                                  op,
                                  &alpha,
                                  half,
                                  &beta,
                                  half,
                                  halfC,
                                  HIP_R_16F,
                                  alg,
                                  descr,
                                  d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, SpgeamInvalidArgs, ::testing::Values(0));
} // namespace
