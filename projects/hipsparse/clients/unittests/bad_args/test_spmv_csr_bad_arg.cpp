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

#include "simple_test_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::expect_each_argument_checked;

    class SpmvCsrInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<int32_t>  d_row_ptr;
        DeviceBuffer<int32_t>  d_col_ind;
        DeviceBuffer<float>    d_val;
        DeviceBuffer<float>    d_x;
        DeviceBuffer<float>    d_y;
        DeviceBuffer<double>   d_f64;
        DeviceBuffer<int8_t>   d_i8;

        void SetUp() override
        {
            const std::vector<int32_t> row_ptr = {0, 2, 3, 6, 7};
            const std::vector<int32_t> col_ind = {0, 2, 3, 0, 1, 2, 1};
            const std::vector<float>   val     = {1.0f, -2.0f, 3.0f, 2.0f, -1.0f, 1.0f, 2.0f};
            const std::vector<float>   x(4, 1.0f);
            const std::vector<float>   y(4, 0.0f);

            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host(row_ptr));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host(col_ind));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(val));
            ASSERT_HIP_SUCCESS(d_x.copy_from_host(x));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(y));

            // Storage for descriptors whose data type differs from the float buffers above.
            // Sized for the matrix and vectors so a call that is not rejected cannot read out of bounds.
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(16, 1.0)));
            ASSERT_HIP_SUCCESS(d_i8.copy_from_host(std::vector<int8_t>(16, 1)));
        }
    };

    TEST_P(SpmvCsrInvalidArgs, BufferSize)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        // Null pointer arguments
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, nullptr, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, nullptr, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, nullptr, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           static_cast<hipDataType>(-1),
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           HIP_R_32F,
                                           static_cast<hipsparseSpMVAlg_t>(-1),
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_C_16F, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpmvCsrInvalidArgs, Preprocess)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha = 1.0f;
        const float                beta  = 0.0f;
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg   = HIPSPARSE_SPMV_ALG_DEFAULT;

        size_t buffer_size = 0;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_bufferSize(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size));

        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size));

        // Null pointer arguments
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, &alpha, nullptr, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, &alpha, matA, nullptr, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, &alpha, matA, vecX, &beta, nullptr, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           HIP_R_32F,
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           static_cast<hipDataType>(-1),
                                           alg,
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           &beta,
                                           vecY,
                                           HIP_R_32F,
                                           static_cast<hipsparseSpMVAlg_t>(-1),
                                           d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_C_16F, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        // Non-null externalBuffer when bufferSize == 0 is rejected by rocSPARSE
        if(buffer_size == 0)
        {
            DeviceBuffer<std::byte> d_nonnull;
            ASSERT_HIP_SUCCESS(d_nonnull.allocate(1));
            ASSERT_EQ(
                hipsparseSpMV_preprocess(
                    handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_nonnull.data()),
                HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    TEST_P(SpmvCsrInvalidArgs, SpMV)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha = 1.0f;
        const float                beta  = 0.0f;
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg   = HIPSPARSE_SPMV_ALG_DEFAULT;

        size_t buffer_size = 0;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_bufferSize(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size));

        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size));

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_preprocess(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()));

        // Null pointer arguments
        ASSERT_EQ(
            hipsparseSpMV(
                nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, &alpha, nullptr, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, &alpha, matA, nullptr, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, &alpha, matA, vecX, &beta, nullptr, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpMV(handle,
                                static_cast<hipsparseOperation_t>(-1),
                                &alpha,
                                matA,
                                vecX,
                                &beta,
                                vecY,
                                HIP_R_32F,
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                op,
                                &alpha,
                                matA,
                                vecX,
                                &beta,
                                vecY,
                                static_cast<hipDataType>(-1),
                                alg,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                op,
                                &alpha,
                                matA,
                                vecX,
                                &beta,
                                vecY,
                                HIP_R_32F,
                                static_cast<hipsparseSpMVAlg_t>(-1),
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpMV(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpMV(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_C_16F, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // A CSR matrix paired with an algorithm for another format. rocSPARSE rejects the
    // pairing in the analysis stage (rocsparse::check_spmv_alg), so preprocess and SpMV
    // return HIPSPARSE_STATUS_INVALID_VALUE. The buffer is null because the status comes
    // before any buffer use.
    TEST_P(SpmvCsrInvalidArgs, NonCsrAlgorithmOnCsrMatrix)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha  = 1.0f;
        const float                beta   = 0.0f;
        const hipsparseOperation_t op     = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   algs[] = {HIPSPARSE_SPMV_COO_ALG1,
                                             HIPSPARSE_SPMV_COO_ALG2,
                                             HIPSPARSE_SPMV_BSR_ALG1,
                                             HIPSPARSE_SPMV_SELL_ALG1};

        for(hipsparseSpMVAlg_t alg : algs)
        {
            SCOPED_TRACE(testing::Message() << "alg=" << alg);
            ASSERT_EQ(hipsparseSpMV_preprocess(
                          handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            ASSERT_EQ(
                hipsparseSpMV(handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    // Null alpha or beta must be rejected in device pointer mode too. The handle is set to
    // device pointer mode so the checks cannot depend on host-side scalar handling.
    TEST_P(SpmvCsrInvalidArgs, NullScalarsInDevicePointerMode)
    {
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSetPointerMode(handle, HIPSPARSE_POINTER_MODE_DEVICE));

        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(
            hipsparseSpMV(handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(handle, op, &alpha, matA, vecX, nullptr, vecY, HIP_R_32F, alg, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Valid enumerations whose data types do not form a supported (A, X, Y, computeType)
    // combination. The supported combinations are listed in hipsparse_spmv.h.
    // Known bug: rocsparse::csrmv_find currently returns rocsparse_status_invalid_value
    // (mapped to HIPSPARSE_STATUS_INVALID_VALUE) instead of rocsparse_status_not_implemented
    // (mapped to HIPSPARSE_STATUS_NOT_SUPPORTED) when a valid type combination is not in the
    // dispatch table. Named with known_bug so CI filters (-*known_bug*) exclude it until fixed.
    TEST_P(SpmvCsrInvalidArgs, UnsupportedTypeCombinationsSpMV_known_bug)
    {
        const hipsparseOperation_t op  = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg = HIPSPARSE_SPMV_ALG_DEFAULT;

        const float  alpha32 = 1.0f;
        const float  beta32  = 0.0f;
        const double alpha64 = 1.0;
        const double beta64  = 0.0;

        // A is f64 while X and Y are f32 (A and X types differ).
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_f64.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_64F);
            hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
            hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);
            ASSERT_EQ(hipsparseSpMV(
                          handle, op, &alpha32, matA, vecX, &beta32, vecY, HIP_R_32F, alg, nullptr),
                      HIPSPARSE_STATUS_NOT_SUPPORTED);
        }

        // A and X are int8 with Y and computeType f64 (the output type has no int8 entry).
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_i8.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_8I);
            hipsparseLocalDnVec vecX(4, d_i8.data(), HIP_R_8I);
            hipsparseLocalDnVec vecY(4, d_f64.data(), HIP_R_64F);
            ASSERT_EQ(hipsparseSpMV(
                          handle, op, &alpha64, matA, vecX, &beta64, vecY, HIP_R_64F, alg, nullptr),
                      HIPSPARSE_STATUS_NOT_SUPPORTED);
        }

        // A, X, and Y are f32, but computeType is f64. Uniform precisions require the
        // compute type to match.
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_val.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_32F);
            hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
            hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);
            ASSERT_EQ(hipsparseSpMV(
                          handle, op, &alpha64, matA, vecX, &beta64, vecY, HIP_R_64F, alg, nullptr),
                      HIPSPARSE_STATUS_NOT_SUPPORTED);
        }

        // A, X, and Y are f32, but computeType is i32.
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_val.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_32F);
            hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
            hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);
            const int32_t       alpha32i = 1;
            const int32_t       beta32i  = 0;
            ASSERT_EQ(
                hipsparseSpMV(
                    handle, op, &alpha32i, matA, vecX, &beta32i, vecY, HIP_R_32I, alg, nullptr),
                HIPSPARSE_STATUS_NOT_SUPPORTED);
        }
    }

    // Incompatible matrix/vector dimensions for non-transpose and transpose.
    // Use a 4x3 matrix (4 rows, 3 cols, row_ptr has 5 entries, col_ind in [0, 2]).
    // Known bug: hipsparseSpMV_bufferSize, hipsparseSpMV_preprocess, and hipsparseSpMV
    // currently return HIPSPARSE_STATUS_SUCCESS instead of HIPSPARSE_STATUS_INVALID_VALUE
    // when vecX or vecY has an incompatible length.
    TEST_P(SpmvCsrInvalidArgs, IncompatibleDimensions_known_bug)
    {
        DeviceBuffer<int32_t> d_rect_row_ptr;
        DeviceBuffer<int32_t> d_rect_col_ind;
        DeviceBuffer<float>   d_rect_val;
        ASSERT_HIP_SUCCESS(d_rect_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
        ASSERT_HIP_SUCCESS(d_rect_col_ind.copy_from_host({0, 1, 2, 0}));
        ASSERT_HIP_SUCCESS(d_rect_val.copy_from_host({1.0f, 1.0f, 1.0f, 1.0f}));

        hipsparseLocalCsr matA(4,
                               3,
                               4,
                               d_rect_row_ptr.data(),
                               d_rect_col_ind.data(),
                               d_rect_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);

        // Non-transpose expects vecX size 3 and vecY size 4.
        // Transpose expects vecX size 4 and vecY size 3.
        hipsparseLocalDnVec vec3(3, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vec4(4, d_y.data(), HIP_R_32F);

        const float              alpha       = 1.0f;
        const float              beta        = 0.0f;
        size_t                   buffer_size = 0;
        const hipsparseSpMVAlg_t alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        // Non-transpose with wrong vecX (4 instead of 3)
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec4,
                                           &beta,
                                           vec4,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec4,
                                           &beta,
                                           vec4,
                                           HIP_R_32F,
                                           alg,
                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha,
                                matA,
                                vec4,
                                &beta,
                                vec4,
                                HIP_R_32F,
                                alg,
                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Non-transpose with wrong vecY (3 instead of 4)
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec3,
                                           &beta,
                                           vec3,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec3,
                                           &beta,
                                           vec3,
                                           HIP_R_32F,
                                           alg,
                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha,
                                matA,
                                vec3,
                                &beta,
                                vec3,
                                HIP_R_32F,
                                alg,
                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Transpose with wrong vecX (3 instead of 4)
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           HIPSPARSE_OPERATION_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec3,
                                           &beta,
                                           vec3,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           HIPSPARSE_OPERATION_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec3,
                                           &beta,
                                           vec3,
                                           HIP_R_32F,
                                           alg,
                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                HIPSPARSE_OPERATION_TRANSPOSE,
                                &alpha,
                                matA,
                                vec3,
                                &beta,
                                vec3,
                                HIP_R_32F,
                                alg,
                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Transpose with wrong vecY (4 instead of 3)
        ASSERT_EQ(hipsparseSpMV_bufferSize(handle,
                                           HIPSPARSE_OPERATION_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec4,
                                           &beta,
                                           vec4,
                                           HIP_R_32F,
                                           alg,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(handle,
                                           HIPSPARSE_OPERATION_TRANSPOSE,
                                           &alpha,
                                           matA,
                                           vec4,
                                           &beta,
                                           vec4,
                                           HIP_R_32F,
                                           alg,
                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(handle,
                                HIPSPARSE_OPERATION_TRANSPOSE,
                                &alpha,
                                matA,
                                vec4,
                                &beta,
                                vec4,
                                HIP_R_32F,
                                alg,
                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Passing externalBuffer == nullptr when buffer_size > 0.
    // Skipped if rocSPARSE requires 0 bytes for all CSR algorithms on this matrix.
    TEST_P(SpmvCsrInvalidArgs, NullBufferWhenBufferSizeNonZero)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha = 1.0f;
        const float                beta  = 0.0f;
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   algs[]
            = {HIPSPARSE_SPMV_ALG_DEFAULT, HIPSPARSE_SPMV_CSR_ALG1, HIPSPARSE_SPMV_CSR_ALG2};

        bool tested_nonzero = false;
        for(hipsparseSpMVAlg_t alg : algs)
        {
            size_t buffer_size = 0;
            ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_bufferSize(
                handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size));
            if(buffer_size > 0)
            {
                tested_nonzero = true;
                SCOPED_TRACE(testing::Message() << "alg=" << alg << " buffer_size=" << buffer_size);
                ASSERT_EQ(hipsparseSpMV_preprocess(
                              handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                          HIPSPARSE_STATUS_INVALID_VALUE);
                ASSERT_EQ(hipsparseSpMV(
                              handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                          HIPSPARSE_STATUS_INVALID_VALUE);
            }
        }
        if(!tested_nonzero)
        {
            GTEST_SKIP() << "No CSR algorithm requires a non-zero external buffer";
        }
    }

    // Unsupported (A, X, Y, computeType) combinations in bufferSize and preprocess.
    // Known bug: hipsparseSpMV_bufferSize and hipsparseSpMV_preprocess currently return
    // HIPSPARSE_STATUS_SUCCESS instead of HIPSPARSE_STATUS_NOT_SUPPORTED.
    TEST_P(SpmvCsrInvalidArgs, UnsupportedTypeCombinationsBufferSizeAndPreprocess_known_bug)
    {
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;
        size_t                     buffer_size = 0;

        const float  alpha32 = 1.0f;
        const float  beta32  = 0.0f;
        const double alpha64 = 1.0;
        const double beta64  = 0.0;

        // A is f64 while X and Y are f32
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_f64.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_64F);
            hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
            hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);
            ASSERT_EQ(
                hipsparseSpMV_bufferSize(
                    handle, op, &alpha32, matA, vecX, &beta32, vecY, HIP_R_32F, alg, &buffer_size),
                HIPSPARSE_STATUS_NOT_SUPPORTED);
            ASSERT_EQ(hipsparseSpMV_preprocess(
                          handle, op, &alpha32, matA, vecX, &beta32, vecY, HIP_R_32F, alg, nullptr),
                      HIPSPARSE_STATUS_NOT_SUPPORTED);
        }

        // A, X, Y are f32, computeType is f64
        {
            hipsparseLocalCsr   matA(4,
                                   4,
                                   static_cast<int64_t>(d_col_ind.size()),
                                   d_row_ptr.data(),
                                   d_col_ind.data(),
                                   d_val.data(),
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_32I,
                                   HIPSPARSE_INDEX_BASE_ZERO,
                                   HIP_R_32F);
            hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
            hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);
            ASSERT_EQ(
                hipsparseSpMV_bufferSize(
                    handle, op, &alpha64, matA, vecX, &beta64, vecY, HIP_R_64F, alg, &buffer_size),
                HIPSPARSE_STATUS_NOT_SUPPORTED);
            ASSERT_EQ(hipsparseSpMV_preprocess(
                          handle, op, &alpha64, matA, vecX, &beta64, vecY, HIP_R_64F, alg, nullptr),
                      HIPSPARSE_STATUS_NOT_SUPPORTED);
        }
    }

    // Non-CSR algorithm on a CSR matrix in bufferSize.
    // Known bug: hipsparseSpMV_bufferSize currently returns HIPSPARSE_STATUS_SUCCESS
    // instead of HIPSPARSE_STATUS_INVALID_VALUE (rocsparse_v2_spmv_buffer_size does not
    // call rocsparse::check_spmv_alg).
    TEST_P(SpmvCsrInvalidArgs, NonCsrAlgorithmOnCsrMatrixBufferSize_known_bug)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   algs[]      = {HIPSPARSE_SPMV_COO_ALG1,
                                                  HIPSPARSE_SPMV_COO_ALG2,
                                                  HIPSPARSE_SPMV_BSR_ALG1,
                                                  HIPSPARSE_SPMV_SELL_ALG1};

        for(hipsparseSpMVAlg_t alg : algs)
        {
            SCOPED_TRACE(testing::Message() << "alg=" << alg);
            ASSERT_EQ(
                hipsparseSpMV_bufferSize(
                    handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    // Non-null externalBuffer when buffer_size == 0 in hipsparseSpMV.
    TEST_P(SpmvCsrInvalidArgs, NonNullBufferWhenBufferSizeZeroSpMV)
    {
        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind.size()),
                               d_row_ptr.data(),
                               d_col_ind.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;
        size_t                     buffer_size = 0;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_bufferSize(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size));
        if(buffer_size != 0)
        {
            GTEST_SKIP() << "Algorithm requires a non-zero buffer";
        }

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_preprocess(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr));

        DeviceBuffer<std::byte> d_nonnull;
        ASSERT_HIP_SUCCESS(d_nonnull.allocate(16));
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_nonnull.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Unsupported CSR index-type combination: 32-bit row offsets with 64-bit column indices.
    // Known bug: bufferSize currently returns HIPSPARSE_STATUS_SUCCESS, and preprocess/SpMV
    // return HIPSPARSE_STATUS_INVALID_VALUE instead of HIPSPARSE_STATUS_NOT_SUPPORTED.
    TEST_P(SpmvCsrInvalidArgs, UnsupportedIndexTypeCombination_known_bug)
    {
        DeviceBuffer<int64_t> d_col_ind64;
        ASSERT_HIP_SUCCESS(d_col_ind64.copy_from_host({0, 2, 3, 0, 1, 2, 1}));

        hipsparseLocalCsr   matA(4,
                               4,
                               static_cast<int64_t>(d_col_ind64.size()),
                               d_row_ptr.data(),
                               d_col_ind64.data(),
                               d_val.data(),
                               HIPSPARSE_INDEX_32I,
                               HIPSPARSE_INDEX_64I,
                               HIPSPARSE_INDEX_BASE_ZERO,
                               HIP_R_32F);
        hipsparseLocalDnVec vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpMV(handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // pre_checkin is the prefix CI selects (TheRock matches pre_checkin/*,
    // Jenkins matches *checkin*).
    INSTANTIATE_TEST_SUITE_P(pre_checkin, SpmvCsrInvalidArgs, ::testing::Values(0));

    // Multi-format bad-argument checks for SpMV across all supported sparse formats.
    class SpmvFormatInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_x;
        DeviceBuffer<float>    d_y;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_x.copy_from_host(std::vector<float>(4, 1.0f)));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(std::vector<float>(4, 0.0f)));
        }
    };

    TEST_P(SpmvFormatInvalidArgs, NullPointersAndEnums)
    {
        hipsparse_simple_test::SmallSpMat matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnVec               vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec               vecY(4, d_y.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_bufferSize(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_bufferSize(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size));

        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV_preprocess(
                handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV_preprocess(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpMV_preprocess(
            handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()));

        ASSERT_EQ(
            hipsparseSpMV(
                nullptr, op, &alpha, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMV(
                handle, op, nullptr, matA, vecX, &beta, vecY, HIP_R_32F, alg, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMV(
                      handle, op, &alpha, matA, vecX, &beta, vecY, HIP_R_8U, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Same checks with a non-null buffer, which must not hide any other invalid argument.
    TEST_P(SpmvFormatInvalidArgs, EachArgument)
    {
        hipsparse_simple_test::SmallSpMat matA(GetParam());
        DeviceBuffer<float>               d_vec;
        ASSERT_HIP_SUCCESS(d_vec.copy_from_host(std::vector<float>(4, 1.0f)));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(256));
        hipsparseLocalDnVec vecX(4, d_vec.data(), HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_vec.data(), HIP_R_32F);

        const float                alpha       = 1.0f;
        const float                beta        = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpMVAlg_t   alg         = HIPSPARSE_SPMV_ALG_DEFAULT;

        // A null buffer (argument 9) is valid when the required size is zero
        expect_each_argument_checked("hipsparseSpMV_bufferSize",
                                     hipsparseSpMV_bufferSize,
                                     {},
                                     handle,
                                     op,
                                     &alpha,
                                     matA,
                                     vecX,
                                     &beta,
                                     vecY,
                                     HIP_R_32F,
                                     alg,
                                     &buffer_size);
        expect_each_argument_checked("hipsparseSpMV_preprocess",
                                     hipsparseSpMV_preprocess,
                                     {9},
                                     handle,
                                     op,
                                     &alpha,
                                     matA,
                                     vecX,
                                     &beta,
                                     vecY,
                                     HIP_R_32F,
                                     alg,
                                     d_buffer.data());
        expect_each_argument_checked("hipsparseSpMV",
                                     hipsparseSpMV,
                                     {9},
                                     handle,
                                     op,
                                     &alpha,
                                     matA,
                                     vecX,
                                     &beta,
                                     vecY,
                                     HIP_R_32F,
                                     alg,
                                     d_buffer.data());
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             SpmvFormatInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO,
                                               HIPSPARSE_FORMAT_COO_AOS,
                                               HIPSPARSE_FORMAT_BSR,
                                               HIPSPARSE_FORMAT_SLICED_ELL),
                             hipsparse_simple_test::format_name);
} // namespace
