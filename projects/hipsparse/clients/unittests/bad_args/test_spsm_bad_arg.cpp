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
#include "hipsparse_local_dnmat.hpp"
#include "simple_test_helpers.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <string>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::format_name;
    using hipsparse_simple_test::null_if;
    using hipsparse_simple_test::SmallSpMat;

    class SpsmInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_b;
        DeviceBuffer<float>    d_c;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_b.copy_from_host(std::vector<float>(16, 1.0f)));
            ASSERT_HIP_SUCCESS(d_c.copy_from_host(std::vector<float>(16, 0.0f)));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(16, 1.0)));
        }
    };

    TEST_P(SpsmInvalidArgs, DescrCreateNull)
    {
        ASSERT_EQ(hipsparseSpSM_createDescr(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(SpsmInvalidArgs, DescrDestroyNull)
    {
        ASSERT_EQ(hipsparseSpSM_destroyDescr(nullptr), HIPSPARSE_STATUS_SUCCESS);
    }

    TEST_P(SpsmInvalidArgs, BufferSize)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat     matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat     matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalSpSMDescr spsmDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSMAlg_t   alg         = HIPSPARSE_SPSM_ALG_DEFAULT;

        // Null pointers
        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                nullptr, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                handle, op, op, nullptr, matA, matB, matC, HIP_R_32F, alg, spsmDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           nullptr,
                                           matB,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           nullptr,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           nullptr,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, nullptr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(
                      handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enums
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           static_cast<hipsparseOperation_t>(-1),
                                           &alpha,
                                           matA,
                                           matB,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           matC,
                                           static_cast<hipDataType>(-1),
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           matC,
                                           HIP_R_32F,
                                           static_cast<hipsparseSpSMAlg_t>(-1),
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                handle, op, op, &alpha, matA, matB, matC, HIP_R_8U, alg, spsmDescr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                handle, op, op, &alpha, matA, matB, matC, HIP_C_16F, alg, spsmDescr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpsmInvalidArgs, AnalysisAndSolve)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat     matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat     matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalSpSMDescr spsmDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSMAlg_t   alg         = HIPSPARSE_SPSM_ALG_DEFAULT;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSM_bufferSize(
            handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        // Analysis null pointers
        ASSERT_EQ(hipsparseSpSM_analysis(nullptr,
                                         op,
                                         op,
                                         &alpha,
                                         matA,
                                         matB,
                                         matC,
                                         HIP_R_32F,
                                         alg,
                                         spsmDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_analysis(handle,
                                         op,
                                         op,
                                         nullptr,
                                         matA,
                                         matB,
                                         matC,
                                         HIP_R_32F,
                                         alg,
                                         spsmDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_analysis(handle,
                                         op,
                                         op,
                                         &alpha,
                                         nullptr,
                                         matB,
                                         matC,
                                         HIP_R_32F,
                                         alg,
                                         spsmDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_analysis(handle,
                                         op,
                                         op,
                                         &alpha,
                                         matA,
                                         nullptr,
                                         matC,
                                         HIP_R_32F,
                                         alg,
                                         spsmDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_analysis(handle,
                                         op,
                                         op,
                                         &alpha,
                                         matA,
                                         matB,
                                         nullptr,
                                         HIP_R_32F,
                                         alg,
                                         spsmDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSM_analysis(
                handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, nullptr, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_analysis(
                      handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSM_analysis(
            handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, d_buffer.data()));

        // Solve null pointers
        ASSERT_EQ(hipsparseSpSM_solve(nullptr,
                                      op,
                                      op,
                                      &alpha,
                                      matA,
                                      matB,
                                      matC,
                                      HIP_R_32F,
                                      alg,
                                      spsmDescr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_solve(handle,
                                      op,
                                      op,
                                      nullptr,
                                      matA,
                                      matB,
                                      matC,
                                      HIP_R_32F,
                                      alg,
                                      spsmDescr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_solve(handle,
                                      op,
                                      op,
                                      &alpha,
                                      nullptr,
                                      matB,
                                      matC,
                                      HIP_R_32F,
                                      alg,
                                      spsmDescr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_solve(handle,
                                      op,
                                      op,
                                      &alpha,
                                      matA,
                                      nullptr,
                                      matC,
                                      HIP_R_32F,
                                      alg,
                                      spsmDescr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_solve(handle,
                                      op,
                                      op,
                                      &alpha,
                                      matA,
                                      matB,
                                      nullptr,
                                      HIP_R_32F,
                                      alg,
                                      spsmDescr,
                                      d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSM_solve(
                handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, nullptr, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSM_solve(
                      handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_spsm currently returns rocsparse_status_success
    // for incompatible matrix dimensions.
    TEST_P(SpsmInvalidArgs, IncompatibleDimensions_known_bug)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat     matBWrong(3, 4, 3, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat     matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalSpSMDescr spsmDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSMAlg_t   alg         = HIPSPARSE_SPSM_ALG_DEFAULT;

        ASSERT_EQ(hipsparseSpSM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matBWrong,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           spsmDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(SpsmInvalidArgs, MismatchedTypes)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat     matB(4, 4, 4, d_f64.data(), HIP_R_64F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat     matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalSpSMDescr spsmDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSMAlg_t   alg         = HIPSPARSE_SPSM_ALG_DEFAULT;

        ASSERT_EQ(
            hipsparseSpSM_bufferSize(
                handle, op, op, &alpha, matA, matB, matC, HIP_R_32F, alg, spsmDescr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpsmInvalidArgs, SolveEx)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat     matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat     matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalSpSMDescr spsmDescr;
        hipsparseHandle_t       h           = handle;
        hipsparseSpMatDescr_t   A           = matA;
        hipsparseDnMatDescr_t   B           = matB;
        hipsparseDnMatDescr_t   C           = matC;
        hipsparseSpSMDescr_t    descr       = spsmDescr;
        const float             alpha       = 1.0f;
        const auto              op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto              badOp       = static_cast<hipsparseOperation_t>(-1);
        size_t                  buffer_size = 0;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSM_bufferSize(h,
                                                          op,
                                                          op,
                                                          &alpha,
                                                          A,
                                                          B,
                                                          C,
                                                          HIP_R_32F,
                                                          HIPSPARSE_SPSM_ALG_DEFAULT,
                                                          descr,
                                                          &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSM_analysis(h,
                                                        op,
                                                        op,
                                                        &alpha,
                                                        A,
                                                        B,
                                                        C,
                                                        HIP_R_32F,
                                                        HIPSPARSE_SPSM_ALG_DEFAULT,
                                                        descr,
                                                        d_buffer.data()));

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpSM_solve_ex(null_if(bad == 0, h),
                                             bad == 1 ? badOp : op,
                                             bad == 2 ? badOp : op,
                                             null_if(bad == 3, &alpha),
                                             null_if(bad == 4, A),
                                             null_if(bad == 5, B),
                                             null_if(bad == 6, C),
                                             bad == 7 ? static_cast<hipDataType>(-1) : HIP_R_32F,
                                             bad == 8 ? static_cast<hipsparseSpSMAlg_t>(-1)
                                                      : HIPSPARSE_SPSM_ALG_DEFAULT,
                                             null_if(bad == 9, descr)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpSM_solve_ex(
                      h, op, op, &alpha, A, B, C, HIP_R_8U, HIPSPARSE_SPSM_ALG_DEFAULT, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpSM_solve_ex(
                      h, op, op, &alpha, A, B, C, HIP_C_16F, HIPSPARSE_SPSM_ALG_DEFAULT, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        // Valid arguments must be accepted: solve_ex takes no buffer, so it must not be
        // rejected by the null buffer check of hipsparseSpSM_solve.
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSM_solve_ex(
            h, op, op, &alpha, A, B, C, HIP_R_32F, HIPSPARSE_SPSM_ALG_DEFAULT, descr));
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             SpsmInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO),
                             format_name);
} // namespace
