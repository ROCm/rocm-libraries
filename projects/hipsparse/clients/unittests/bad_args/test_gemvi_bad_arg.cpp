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
    using hipsparse_simple_test::expect_each_argument_checked;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class GemviInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t               handle;
        hipsparse_simple_test::LocalMatDescr descr;
        DeviceBuffer<int>                    d_row_ptr;
        DeviceBuffer<int>                    d_col_ind;
        DeviceBuffer<int>                    d_mask_ptr;
        DeviceBuffer<int>                    d_end_ptr;
        DeviceBuffer<T>                      d_val;
        DeviceBuffer<T>                      d_bsr_val;
        DeviceBuffer<T>                      d_dense;
        DeviceBuffer<T>                      d_x;
        DeviceBuffer<T>                      d_y;
        DeviceBuffer<std::byte>              d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_mask_ptr.copy_from_host({0, 1}));
            ASSERT_HIP_SUCCESS(d_end_ptr.copy_from_host({1, 2}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_bsr_val.allocate(8));
            ASSERT_HIP_SUCCESS(d_dense.allocate(16));
            ASSERT_HIP_SUCCESS(d_x.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_y.copy_from_host(make_values<T>({0.0, 0.0, 0.0, 0.0})));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(GemviInvalidArgs);

    TYPED_TEST_P(GemviInvalidArgs, Gemvi)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& d_col_ind = this->d_col_ind;
        auto& d_dense   = this->d_dense;
        auto& d_x       = this->d_x;
        auto& d_y       = this->d_y;
        auto& d_buf     = this->d_buf;

        const T                    alpha   = make_DataType<T>(1.0);
        const T                    beta    = make_DataType<T>(0.0);
        const hipsparseOperation_t op      = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                 badOp   = static_cast<hipsparseOperation_t>(-1);
        const hipsparseIndexBase_t base    = HIPSPARSE_INDEX_BASE_ZERO;
        const auto                 badBase = static_cast<hipsparseIndexBase_t>(-1);
        int                        bufSize = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(nullptr, op, 4, 4, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(handle, badOp, 4, 4, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(handle, op, -1, 4, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(handle, op, 4, -1, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(handle, op, 4, 4, -1, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi_bufferSize)(handle, op, 4, 4, 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(nullptr,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            badOp,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            -1,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            -1,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            nullptr,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            nullptr,
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            0,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            -1,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            nullptr,
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            nullptr,
                                            &beta,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            nullptr,
                                            d_y.data(),
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            nullptr,
                                            base,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(handle,
                                            op,
                                            4,
                                            4,
                                            &alpha,
                                            d_dense.data(),
                                            4,
                                            4,
                                            d_x.data(),
                                            d_col_ind.data(),
                                            &beta,
                                            d_y.data(),
                                            badBase,
                                            d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(GemviInvalidArgs, EachArgument)
    {
        using T             = TypeParam;
        T   one             = make_DataType<T>(1.0);
        int buffer_size_int = 0;

        expect_each_argument_checked("gemvi_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, gemvi_bufferSize),
                                     {},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
                                     4,
                                     4,
                                     &buffer_size_int);
        expect_each_argument_checked("gemvi",
                                     HIPSPARSE_TYPED(TypeParam, gemvi),
                                     {/* pBuffer */ 13},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
                                     4,
                                     &one,
                                     this->d_dense.data(),
                                     4,
                                     4,
                                     this->d_x.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->d_y.data(),
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     this->d_buf.data());
    }

    TYPED_TEST_P(GemviInvalidArgs, TooManyNonzeros)
    {
        using T       = TypeParam;
        const T alpha = make_DataType<T>(1.0);
        const T beta  = make_DataType<T>(1.0);

        // The sparse vector cannot have more non-zeros than the matrix has columns
        ASSERT_EQ(HIPSPARSE_TYPED(T, gemvi)(this->handle,
                                            HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                            4,
                                            4,
                                            &alpha,
                                            this->d_dense.data(),
                                            4,
                                            5,
                                            this->d_x.data(),
                                            this->d_col_ind.data(),
                                            &beta,
                                            this->d_y.data(),
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            this->d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    REGISTER_TYPED_TEST_SUITE_P(GemviInvalidArgs, TooManyNonzeros, EachArgument, Gemvi);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   GemviInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
