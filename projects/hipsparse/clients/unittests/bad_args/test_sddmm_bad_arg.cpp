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

    class SddmmInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_a;
        DeviceBuffer<float>    d_b;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_a.copy_from_host(std::vector<float>(16, 1.0f)));
            ASSERT_HIP_SUCCESS(d_b.copy_from_host(std::vector<float>(16, 1.0f)));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(16, 1.0)));
        }
    };

    TEST_P(SddmmInvalidArgs, BufferSize)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_a.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matC(GetParam(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSDDMMAlg_t  alg         = HIPSPARSE_SDDMM_ALG_DEFAULT;

        // Null pointer arguments
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, nullptr, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matA, nullptr, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, nullptr, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM_bufferSize(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSDDMM_bufferSize(handle,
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
        ASSERT_EQ(hipsparseSDDMM_bufferSize(handle,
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
        ASSERT_EQ(hipsparseSDDMM_bufferSize(handle,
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
        ASSERT_EQ(hipsparseSDDMM_bufferSize(handle,
                                            op,
                                            op,
                                            &alpha,
                                            matA,
                                            matB,
                                            &beta,
                                            matC,
                                            HIP_R_32F,
                                            static_cast<hipsparseSDDMMAlg_t>(-1),
                                            &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSDDMM_bufferSize(
                      handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_8U, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_C_16F, alg, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SddmmInvalidArgs, PreprocessAndCompute)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_a.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matC(GetParam(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSDDMMAlg_t  alg         = HIPSPARSE_SDDMM_ALG_DEFAULT;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSDDMM_bufferSize(
            handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        // Preprocess null pointers
        ASSERT_EQ(
            hipsparseSDDMM_preprocess(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM_preprocess(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM_preprocess(handle,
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
        ASSERT_EQ(hipsparseSDDMM_preprocess(handle,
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
            hipsparseSDDMM_preprocess(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM_preprocess(handle,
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
            hipsparseSDDMM(
                nullptr, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSDDMM(
                handle, op, op, nullptr, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM(handle,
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
        ASSERT_EQ(hipsparseSDDMM(handle,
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
            hipsparseSDDMM(
                handle, op, op, &alpha, matA, matB, nullptr, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM(handle,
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
        ASSERT_EQ(hipsparseSDDMM(handle,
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
            hipsparseSDDMM(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_8U, alg, d_buffer.data()),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Known bug: rocsparse_sddmm_buffer_size currently returns rocsparse_status_success
    // for incompatible matrix dimensions.
    TEST_P(SddmmInvalidArgs, IncompatibleDimensions_known_bug)
    {
        hipsparseLocalDnMat matAWrong(3, 4, 3, d_a.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matC(GetParam(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSDDMMAlg_t  alg         = HIPSPARSE_SDDMM_ALG_DEFAULT;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matAWrong, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM_preprocess(handle,
                                            op,
                                            op,
                                            &alpha,
                                            matAWrong,
                                            matB,
                                            &beta,
                                            matC,
                                            HIP_R_32F,
                                            alg,
                                            d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSDDMM(handle,
                                 op,
                                 op,
                                 &alpha,
                                 matAWrong,
                                 matB,
                                 &beta,
                                 matC,
                                 HIP_R_32F,
                                 alg,
                                 d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_sddmm currently returns rocsparse_status_invalid_value
    // instead of rocsparse_status_not_implemented for mismatched valid data types.
    TEST_P(SddmmInvalidArgs, MismatchedTypes_known_bug)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_f64.data(), HIP_R_64F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matB(4, 4, 4, d_b.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matC(GetParam(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSDDMMAlg_t  alg         = HIPSPARSE_SDDMM_ALG_DEFAULT;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSDDMM_bufferSize(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSDDMM(
                handle, op, op, &alpha, matA, matB, &beta, matC, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    class SddmmBatchedInvalidArgs : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(SddmmBatchedInvalidArgs, IncompatibleBatchCounts)
    {
        hipsparseLocalHandle_t  handle;
        DeviceBuffer<float>     d_dense;
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_dense.copy_from_host(std::vector<float>(16 * 10, 0.0f)));
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));

        hipsparseLocalDnMat matA(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseLocalDnMat matB(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matC(HIPSPARSE_FORMAT_CSR);
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCsrSetStridedBatch(matC, 5, 5, 4));

        const float                alpha = 1.0f;
        const float                beta  = 0.0f;
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;

        // The batch counts of A and B must be one or match the batch count of C
        const int counts[][2] = {{1, 10}, {10, 1}, {10, 10}};
        for(const auto& count : counts)
        {
            SCOPED_TRACE(::testing::Message()
                         << "batch counts A=" << count[0] << " B=" << count[1] << " C=5");
            ASSERT_HIPSPARSE_SUCCESS(
                hipsparseDnMatSetStridedBatch(matA, count[0], count[0] == 1 ? 0 : 16));
            ASSERT_HIPSPARSE_SUCCESS(
                hipsparseDnMatSetStridedBatch(matB, count[1], count[1] == 1 ? 0 : 16));
            ASSERT_EQ(hipsparseSDDMM(handle,
                                     op,
                                     op,
                                     &alpha,
                                     matA,
                                     matB,
                                     &beta,
                                     matC,
                                     HIP_R_32F,
                                     HIPSPARSE_SDDMM_ALG_DEFAULT,
                                     d_buffer.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, SddmmBatchedInvalidArgs, ::testing::Values(0));

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             SddmmInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO,
                                               HIPSPARSE_FORMAT_COO_AOS),
                             format_name);
} // namespace
