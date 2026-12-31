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

    class DenseToSparseInvalidArgs : public ::testing::TestWithParam<hipsparseFormat_t>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<float>    d_dense;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_dense.copy_from_host(std::vector<float>(16, 1.0f)));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(16, 1.0)));
        }
    };

    TEST_P(DenseToSparseInvalidArgs, BufferSize)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matB(GetParam(), HIP_R_32F);

        size_t                            buffer_size = 0;
        const hipsparseDenseToSparseAlg_t alg         = HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT;

        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(nullptr, matA, matB, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(handle, nullptr, matB, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(handle, matA, nullptr, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(handle, matA, matB, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseDenseToSparse_bufferSize(
                handle, matA, matB, static_cast<hipsparseDenseToSparseAlg_t>(-1), &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(DenseToSparseInvalidArgs, Analysis)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matB(GetParam(), HIP_R_32F);

        const hipsparseDenseToSparseAlg_t alg         = HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT;
        size_t                            buffer_size = 0;
        ASSERT_HIPSPARSE_SUCCESS(
            hipsparseDenseToSparse_bufferSize(handle, matA, matB, alg, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        ASSERT_EQ(hipsparseDenseToSparse_analysis(nullptr, matA, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_analysis(handle, nullptr, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_analysis(handle, matA, nullptr, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_analysis(handle, matA, matB, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseDenseToSparse_analysis(
                handle, matA, matB, static_cast<hipsparseDenseToSparseAlg_t>(-1), d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(DenseToSparseInvalidArgs, Convert)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matB(GetParam(), HIP_R_32F);

        const hipsparseDenseToSparseAlg_t alg         = HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT;
        size_t                            buffer_size = 0;
        ASSERT_HIPSPARSE_SUCCESS(
            hipsparseDenseToSparse_bufferSize(handle, matA, matB, alg, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        ASSERT_EQ(hipsparseDenseToSparse_convert(nullptr, matA, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_convert(handle, nullptr, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_convert(handle, matA, nullptr, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_convert(handle, matA, matB, alg, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseDenseToSparse_convert(
                handle, matA, matB, static_cast<hipsparseDenseToSparseAlg_t>(-1), d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_dense_to_sparse currently returns rocsparse_status_success
    // for incompatible matrix dimensions.
    TEST_P(DenseToSparseInvalidArgs, IncompatibleDimensions_known_bug)
    {
        hipsparseLocalDnMat matAWrong(3, 4, 3, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matB(GetParam(), HIP_R_32F);

        const hipsparseDenseToSparseAlg_t alg         = HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT;
        size_t                            buffer_size = 0;
        DeviceBuffer<std::byte>           d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(handle, matAWrong, matB, alg, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_analysis(handle, matAWrong, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDenseToSparse_convert(handle, matAWrong, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_dense_to_sparse currently returns rocsparse_status_success
    // instead of rocsparse_status_not_implemented for mismatched valid data types.
    TEST_P(DenseToSparseInvalidArgs, MismatchedTypes_known_bug)
    {
        hipsparseLocalDnMat matA(4, 4, 4, d_f64.data(), HIP_R_64F, HIPSPARSE_ORDER_COL);
        SmallSpMat          matB(GetParam(), HIP_R_32F);

        const hipsparseDenseToSparseAlg_t alg         = HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT;
        size_t                            buffer_size = 0;
        DeviceBuffer<std::byte>           d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(hipsparseDenseToSparse_bufferSize(handle, matA, matB, alg, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseDenseToSparse_analysis(handle, matA, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseDenseToSparse_convert(handle, matA, matB, alg, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             DenseToSparseInvalidArgs,
                             ::testing::Values(HIPSPARSE_FORMAT_CSR,
                                               HIPSPARSE_FORMAT_CSC,
                                               HIPSPARSE_FORMAT_COO,
                                               HIPSPARSE_FORMAT_BLOCKED_ELL),
                             format_name);
} // namespace
