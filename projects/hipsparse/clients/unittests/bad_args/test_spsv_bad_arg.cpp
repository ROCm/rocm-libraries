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
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::format_name;
    using hipsparse_simple_test::SmallSpMat;

    class SpsvInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_x;
        DeviceBuffer<float>    d_y;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_x.copy_from_host(std::vector<float>(4, 1.0f)));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(std::vector<float>(4, 0.0f)));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(4, 1.0)));
        }
    };

    TEST_P(SpsvInvalidArgs, DescrCreateNull)
    {
        ASSERT_EQ(hipsparseSpSV_createDescr(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(SpsvInvalidArgs, DescrDestroyNull)
    {
        ASSERT_EQ(hipsparseSpSV_destroyDescr(nullptr), HIPSPARSE_STATUS_SUCCESS);
    }

    TEST_P(SpsvInvalidArgs, BufferSize)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnVec     vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec     vecY(4, d_y.data(), HIP_R_32F);
        hipsparseLocalSpSVDescr spsvDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSVAlg_t   alg         = HIPSPARSE_SPSV_ALG_DEFAULT;

        // Null pointers
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                nullptr, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, nullptr, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, nullptr, vecX, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, matA, nullptr, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, matA, vecX, nullptr, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_bufferSize(
                      handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, nullptr, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_bufferSize(
                      handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enums
        ASSERT_EQ(hipsparseSpSV_bufferSize(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           &alpha,
                                           matA,
                                           vecX,
                                           vecY,
                                           HIP_R_32F,
                                           alg,
                                           spsvDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_bufferSize(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           vecY,
                                           static_cast<hipDataType>(-1),
                                           alg,
                                           spsvDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_bufferSize(handle,
                                           op,
                                           &alpha,
                                           matA,
                                           vecX,
                                           vecY,
                                           HIP_R_32F,
                                           static_cast<hipsparseSpSVAlg_t>(-1),
                                           spsvDescr,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpSV_bufferSize(
                      handle, op, &alpha, matA, vecX, vecY, HIP_R_8U, alg, spsvDescr, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, matA, vecX, vecY, HIP_C_16F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpsvInvalidArgs, AnalysisAndSolve)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnVec     vecX(4, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec     vecY(4, d_y.data(), HIP_R_32F);
        hipsparseLocalSpSVDescr spsvDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSVAlg_t   alg         = HIPSPARSE_SPSV_ALG_DEFAULT;

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSV_bufferSize(
            handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        // Analysis null pointers
        ASSERT_EQ(
            hipsparseSpSV_analysis(
                nullptr, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_analysis(
                handle, op, nullptr, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_analysis(handle,
                                         op,
                                         &alpha,
                                         nullptr,
                                         vecX,
                                         vecY,
                                         HIP_R_32F,
                                         alg,
                                         spsvDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_analysis(handle,
                                         op,
                                         &alpha,
                                         matA,
                                         nullptr,
                                         vecY,
                                         HIP_R_32F,
                                         alg,
                                         spsvDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_analysis(handle,
                                         op,
                                         &alpha,
                                         matA,
                                         vecX,
                                         nullptr,
                                         HIP_R_32F,
                                         alg,
                                         spsvDescr,
                                         d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_analysis(
                handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, nullptr, d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpSV_analysis(
                      handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseSpSV_analysis(
            handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, d_buffer.data()));

        // Solve null pointers
        ASSERT_EQ(
            hipsparseSpSV_solve(nullptr, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, nullptr, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, &alpha, nullptr, vecX, vecY, HIP_R_32F, alg, spsvDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, &alpha, matA, nullptr, vecY, HIP_R_32F, alg, spsvDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, &alpha, matA, vecX, nullptr, HIP_R_32F, alg, spsvDescr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);

        // Solve invalid enum / unsupported compute type
        ASSERT_EQ(hipsparseSpSV_solve(handle,
                                      static_cast<hipsparseOperation_t>(-1),
                                      &alpha,
                                      matA,
                                      vecX,
                                      vecY,
                                      HIP_R_32F,
                                      alg,
                                      spsvDescr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpSV_solve(handle, op, &alpha, matA, vecX, vecY, HIP_R_8U, alg, spsvDescr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Known bug: rocsparse_spsv currently returns rocsparse_status_success
    // for incompatible vector dimensions.
    TEST_P(SpsvInvalidArgs, IncompatibleDimensions_known_bug)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnVec     vecXWrong(3, d_x.data(), HIP_R_32F);
        hipsparseLocalDnVec     vecY(4, d_y.data(), HIP_R_32F);
        hipsparseLocalSpSVDescr spsvDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSVAlg_t   alg         = HIPSPARSE_SPSV_ALG_DEFAULT;

        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, matA, vecXWrong, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(SpsvInvalidArgs, MismatchedTypes)
    {
        SmallSpMat              matA(GetParam(), HIP_R_32F);
        hipsparseLocalDnVec     vecX(4, d_f64.data(), HIP_R_64F);
        hipsparseLocalDnVec     vecY(4, d_y.data(), HIP_R_32F);
        hipsparseLocalSpSVDescr spsvDescr;

        const float                alpha       = 1.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const hipsparseSpSVAlg_t   alg         = HIPSPARSE_SPSV_ALG_DEFAULT;

        ASSERT_EQ(
            hipsparseSpSV_bufferSize(
                handle, op, &alpha, matA, vecX, vecY, HIP_R_32F, alg, spsvDescr, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             SpsvInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO),
                             format_name);
} // namespace
