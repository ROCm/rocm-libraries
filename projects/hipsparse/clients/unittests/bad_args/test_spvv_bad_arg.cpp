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

#include "hipsparse_local_spvec.hpp"
#include "simple_test_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;

    class SpvvInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<int32_t>  d_idx;
        DeviceBuffer<float>    d_x;
        DeviceBuffer<float>    d_y;
        DeviceBuffer<double>   d_f64;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_idx.copy_from_host({0, 2}));
            ASSERT_HIP_SUCCESS(d_x.copy_from_host({1.0f, 2.0f}));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(std::vector<float>(4, 1.0f)));
            ASSERT_HIP_SUCCESS(d_f64.copy_from_host(std::vector<double>(4, 1.0)));
        }
    };

    TEST_P(SpvvInvalidArgs, BufferSize)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        float                      result      = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;

        // Null pointer arguments
        ASSERT_EQ(
            hipsparseSpVV_bufferSize(nullptr, op, vecX, vecY, &result, HIP_R_32F, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, nullptr, vecY, &result, HIP_R_32F, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, vecX, nullptr, &result, HIP_R_32F, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, vecX, vecY, nullptr, HIP_R_32F, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV_bufferSize(handle, op, vecX, vecY, &result, HIP_R_32F, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpVV_bufferSize(handle,
                                           static_cast<hipsparseOperation_t>(-1),
                                           vecX,
                                           vecY,
                                           &result,
                                           HIP_R_32F,
                                           &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV_bufferSize(
                      handle, op, vecX, vecY, &result, static_cast<hipDataType>(-1), &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpVV_bufferSize(handle, op, vecX, vecY, &result, HIP_R_8U, &buffer_size),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, vecX, vecY, &result, HIP_C_16F, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    TEST_P(SpvvInvalidArgs, SpVV)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        float                      result      = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;

        ASSERT_HIPSPARSE_SUCCESS(
            hipsparseSpVV_bufferSize(handle, op, vecX, vecY, &result, HIP_R_32F, &buffer_size));
        DeviceBuffer<std::byte> d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(buffer_size > 0 ? buffer_size : 16));

        // Null pointer arguments
        ASSERT_EQ(hipsparseSpVV(nullptr, op, vecX, vecY, &result, HIP_R_32F, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV(handle, op, nullptr, vecY, &result, HIP_R_32F, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, nullptr, &result, HIP_R_32F, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecY, nullptr, HIP_R_32F, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecY, &result, HIP_R_32F, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        // Invalid enum values
        ASSERT_EQ(hipsparseSpVV(handle,
                                static_cast<hipsparseOperation_t>(-1),
                                vecX,
                                vecY,
                                &result,
                                HIP_R_32F,
                                d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpVV(
                handle, op, vecX, vecY, &result, static_cast<hipDataType>(-1), d_buffer.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);

        // Unsupported compute types
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecY, &result, HIP_R_8U, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecY, &result, HIP_C_16F, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // Known bug: rocsparse_spvv currently returns rocsparse_status_success
    // when vecX and vecY have different sizes.
    TEST_P(SpvvInvalidArgs, IncompatibleDimensions_known_bug)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecYWrong(3, d_y.data(), HIP_R_32F);

        float                      result      = 0.0f;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, vecX, vecYWrong, &result, HIP_R_32F, &buffer_size),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecYWrong, &result, HIP_R_32F, d_buffer.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_spvv currently returns rocsparse_status_invalid_value
    // instead of rocsparse_status_not_implemented for mismatched valid data types.
    TEST_P(SpvvInvalidArgs, MismatchedTypes_known_bug)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_f64.data(), HIP_R_64F);

        double                     result      = 0.0;
        size_t                     buffer_size = 0;
        const hipsparseOperation_t op          = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        DeviceBuffer<std::byte>    d_buffer;
        ASSERT_HIP_SUCCESS(d_buffer.allocate(64));

        ASSERT_EQ(
            hipsparseSpVV_bufferSize(handle, op, vecX, vecY, &result, HIP_R_64F, &buffer_size),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
        ASSERT_EQ(hipsparseSpVV(handle, op, vecX, vecY, &result, HIP_R_64F, d_buffer.data()),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, SpvvInvalidArgs, ::testing::Values(0));
} // namespace
