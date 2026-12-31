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

#include <cstdint>
#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <vector>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;

    class AxpbyInvalidArgs : public ::testing::TestWithParam<int>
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

    TEST_P(AxpbyInvalidArgs, NullPointers)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float alpha = 1.0f;
        const float beta  = 1.0f;

        ASSERT_EQ(hipsparseAxpby(nullptr, &alpha, vecX, &beta, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseAxpby(handle, nullptr, vecX, &beta, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseAxpby(handle, &alpha, nullptr, &beta, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseAxpby(handle, &alpha, vecX, nullptr, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseAxpby(handle, &alpha, vecX, &beta, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(AxpbyInvalidArgs, NullScalarsInDevicePointerMode)
    {
        ASSERT_HIPSPARSE_SUCCESS(hipsparseSetPointerMode(handle, HIPSPARSE_POINTER_MODE_DEVICE));

        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_y.data(), HIP_R_32F);

        const float alpha = 1.0f;
        const float beta  = 1.0f;

        ASSERT_EQ(hipsparseAxpby(handle, nullptr, vecX, &beta, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseAxpby(handle, &alpha, vecX, nullptr, vecY),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Known bug: rocsparse_axpby currently returns rocsparse_status_success
    // when vecX and vecY have different sizes.
    TEST_P(AxpbyInvalidArgs, IncompatibleDimensions_known_bug)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecYWrong(3, d_y.data(), HIP_R_32F);

        const float alpha = 1.0f;
        const float beta  = 1.0f;

        ASSERT_EQ(hipsparseAxpby(handle, &alpha, vecX, &beta, vecYWrong),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(AxpbyInvalidArgs, MismatchedTypes)
    {
        hipsparseLocalSpVec vecX(4,
                                 2,
                                 d_idx.data(),
                                 d_x.data(),
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F);
        hipsparseLocalDnVec vecY(4, d_f64.data(), HIP_R_64F);

        const float alpha = 1.0f;
        const float beta  = 1.0f;

        ASSERT_EQ(hipsparseAxpby(handle, &alpha, vecX, &beta, vecY),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, AxpbyInvalidArgs, ::testing::Values(0));
} // namespace
