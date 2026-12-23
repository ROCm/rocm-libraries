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

#include "hipsparse_local_dnmat.hpp"
#include "simple_test_helpers.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::format_name;
    using hipsparse_simple_test::SmallSpMat;

    class SpmmInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_b;
        DeviceBuffer<float>    d_c;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_b.copy_from_host(std::vector<float>(16, 1.0f)));
            ASSERT_HIP_SUCCESS(d_c.copy_from_host(std::vector<float>(16, 0.0f)));
        }
    };

    TEST_P(SpmmInvalidArgs, BufferSize)
    {
        SmallSpMat          matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMMAlg_t   alg         = HIPSPARSE_SPMM_ALG_DEFAULT;

        // Null pointer arguments
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, nullptr, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, nullptr, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, nullptr, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_bufferSize(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpMM_bufferSize(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_bufferSize(handle,
                                           op,
                                           static_cast<hipsparseOperation_t>(-1),
                                           &alpha,
                                           matA,
                                           matB,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           &beta,
                                           matC,
                                           static_cast<hipDataType>(-1),
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_bufferSize(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           static_cast<hipsparseSpMMAlg_t>(-1),
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpMM_bufferSize(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_8U, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_C_16F, alg, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpmmInvalidArgs, PreprocessAndCompute)
    {
        SmallSpMat          matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMMAlg_t   alg         = HIPSPARSE_SPMM_ALG_DEFAULT;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMM_bufferSize(
            handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        // Preprocess null pointers
        ASSERT_EQ(
            hipsparseSpMM_preprocess(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_preprocess(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_preprocess(handle,
                                           op,
                                           op,
                                           &alpha,
                                           nullptr,
                                           matB,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_preprocess(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           nullptr,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM_preprocess(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_preprocess(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matB,
                                           &beta,
                                           nullptr,
                                           HIP_R_32F,
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Compute null pointers
        ASSERT_EQ(
            hipsparseSpMM(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM(handle,
                                op,
                                op,
                                &alpha,
                                nullptr,
                                matB,
                                &beta,
                                matC,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM(handle,
                                op,
                                op,
                                &alpha,
                                matA,
                                nullptr,
                                &beta,
                                matC,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM(handle,
                                op,
                                op,
                                &alpha,
                                matA,
                                matB,
                                &beta,
                                nullptr,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values / unsupported compute types
        ASSERT_EQ(hipsparseSpMM(handle,
                                static_cast<hipsparseOperation_t>(-1),
                                op,
                                &alpha,
                                matA,
                                matB,
                                &beta,
                                matC,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMM(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_8U, alg, d_buffer.data()),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Known bug: rocsparse_spmm currently returns rocsparse_status_success
    // for incompatible matrix dimensions.
    TEST_P(SpmmInvalidArgs, IncompatibleDimensions_known_bug)
    {
        SmallSpMat          matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnMat matBWrong(3, 4, 3, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMMAlg_t   alg         = HIPSPARSE_SPMM_ALG_DEFAULT;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, matBWrong, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM_preprocess(handle,
                                           op,
                                           op,
                                           &alpha,
                                           matA,
                                           matBWrong,
                                           &beta,
                                           matC,
                                           HIP_R_32F,
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMM(handle,
                                op,
                                op,
                                &alpha,
                                matA,
                                matBWrong,
                                &beta,
                                matC,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_spmm currently returns rocsparse_status_invalid_value
    // instead of rocsparse_status_not_implemented for mismatched valid data types.
    TEST_P(SpmmInvalidArgs, MismatchedTypes_known_bug)
    {
        SmallSpMat          matA(GetParam(), HIP_R_64F);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matC(4, 4, 4, d_c.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMMAlg_t   alg         = HIPSPARSE_SPMM_ALG_DEFAULT;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSpMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpMM(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Calls SpMM on matrices with the given batch counts and expects the given status.
    void expect_batched_spmm_status(
        hipsparseFormat_t format, int batchA, int batchB, int batchC, hipsparseStatus_t expected)
    {
        SCOPED_TRACE(::testing::Message()
                     << "batch counts A=" << batchA << " B=" << batchB << " C=" << batchC);

        hipsparseLocalHandle_t  handle;
        DeviceBuffer<float>     d_dense;
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_dense.copy_from_host(std::vector<float>(16 * 10, 0.0f)));
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));

        SmallSpMat          matA(format);
        hipsparseLocalDnMat matB(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matC(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        switch(format)
        {
        case HIPSPARSE_FORMAT_CSR:
            ASSERT_HIPSPARSE_SUCCESS(hipsparseCsrSetStridedBatch(
                matA, batchA, batchA == 1 ? 0 : 5, batchA == 1 ? 0 : 4));
            break;
        case HIPSPARSE_FORMAT_CSC:
            ASSERT_HIPSPARSE_SUCCESS(hipsparseCsrSetStridedBatch(
                matA, batchA, batchA == 1 ? 0 : 5, batchA == 1 ? 0 : 4));
            break;
        case HIPSPARSE_FORMAT_COO:
            ASSERT_HIPSPARSE_SUCCESS(
                hipsparseCooSetStridedBatch(matA, batchA, batchA == 1 ? 0 : 4));
            break;
        default:
            ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMatSetStridedBatch(matA, batchA));
            break;
        }
        ASSERT_HIPSPARSE_SUCCESS(hipsparseDnMatSetStridedBatch(matB, batchB, batchB == 1 ? 0 : 16));
        ASSERT_HIPSPARSE_SUCCESS(hipsparseDnMatSetStridedBatch(matC, batchC, batchC == 1 ? 0 : 16));

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMMAlg_t   alg         = HIPSPARSE_SPMM_ALG_DEFAULT;

        // Incompatible batch counts are only detected by the compute stage
        if(expected == HIPSPARSE_STATUS_NOT_SUPPORTED)
        {
            ASSERT_EQ(
                hipsparseSpMM_bufferSize(
                    handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
                expected);
            ASSERT_EQ(hipsparseSpMM_preprocess(handle,
                                               op,
                                               op,
                                               &alpha,
                                               matA,
                                               matB,
                                               &beta,
                                               matC,
                                               HIP_R_32F,
                                               alg,
                                               d_buffer.data()),
                      expected);
        }
        ASSERT_EQ(
            hipsparseSpMM(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            expected);
    }

    TEST_P(SpmmInvalidArgs, Batched)
    {
        if(GetParam() == HIPSPARSE_FORMAT_BSR)
        {
            // Batched BSR is not supported, whichever of the matrices is batched
            const int counts[][3]
                = {{1, 2, 2}, {2, 1, 2}, {2, 2, 2}, {2, 1, 1}, {1, 2, 1}, {1, 1, 2}};
            for(const auto& count : counts)
            {
                ASSERT_NO_FATAL_FAILURE(expect_batched_spmm_status(
                    GetParam(), count[0], count[1], count[2], HIPSPARSE_STATUS_NOT_SUPPORTED));
            }
        }
        else if(GetParam() != HIPSPARSE_FORMAT_BLOCKED_ELL)
        {
            // The batch counts of A and B must be one or match the batch count of C
            const int counts[][3] = {{1, 10, 5}, {10, 1, 5}, {10, 10, 5}};
            for(const auto& count : counts)
            {
                ASSERT_NO_FATAL_FAILURE(expect_batched_spmm_status(
                    GetParam(), count[0], count[1], count[2], HIPSPARSE_STATUS_INVALID_VALUE));
            }
        }
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             SpmmInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO,
                                               HIPSPARSE_FORMAT_BLOCKED_ELL,
                                               HIPSPARSE_FORMAT_BSR),
                             format_name);
} // namespace
