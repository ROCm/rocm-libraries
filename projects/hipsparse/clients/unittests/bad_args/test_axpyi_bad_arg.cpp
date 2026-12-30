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

#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class AxpyiInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t handle;
        DeviceBuffer<int>      d_ind;
        DeviceBuffer<T>        d_xval;
        DeviceBuffer<T>        d_y;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_ind.copy_from_host({0, 2, 3}));
            ASSERT_HIP_SUCCESS(d_xval.copy_from_host(make_values<T>({1.0, 2.0, 3.0})));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
        }
    };

    TYPED_TEST_SUITE_P(AxpyiInvalidArgs);

    TYPED_TEST_P(AxpyiInvalidArgs, Axpyi)
    {
        using T      = TypeParam;
        auto& handle = this->handle;
        auto& d_ind  = this->d_ind;
        auto& d_xval = this->d_xval;
        auto& d_y    = this->d_y;

        const T                    alpha   = make_DataType<T>(1.0);
        const int                  nnz     = 3;
        const hipsparseIndexBase_t base    = HIPSPARSE_INDEX_BASE_ZERO;
        const auto                 badBase = static_cast<hipsparseIndexBase_t>(-1);

        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      nullptr, nnz, &alpha, d_xval.data(), d_ind.data(), d_y.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      handle, -1, &alpha, d_xval.data(), d_ind.data(), d_y.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      handle, nnz, nullptr, d_xval.data(), d_ind.data(), d_y.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, axpyi)(handle, nnz, &alpha, nullptr, d_ind.data(), d_y.data(), base),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      handle, nnz, &alpha, d_xval.data(), nullptr, d_y.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      handle, nnz, &alpha, d_xval.data(), d_ind.data(), nullptr, base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, axpyi)(
                      handle, nnz, &alpha, d_xval.data(), d_ind.data(), d_y.data(), badBase),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    REGISTER_TYPED_TEST_SUITE_P(AxpyiInvalidArgs, Axpyi);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   AxpyiInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
