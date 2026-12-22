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
    class CsrmmInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t               handle;
        hipsparse_simple_test::LocalMatDescr descr;
        DeviceBuffer<int>                    d_row_ptr;
        DeviceBuffer<int>                    d_col_ind;
        DeviceBuffer<T>                      d_val;
        DeviceBuffer<T>                      d_bsr_val;
        DeviceBuffer<T>                      d_B;
        DeviceBuffer<T>                      d_C;
        DeviceBuffer<std::byte>              d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_bsr_val.allocate(8));
            ASSERT_HIP_SUCCESS(d_B.allocate(16));
            ASSERT_HIP_SUCCESS(d_C.allocate(16));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(CsrmmInvalidArgs);

    TYPED_TEST_P(CsrmmInvalidArgs, Csrmm)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_val     = this->d_val;
        auto& d_B       = this->d_B;
        auto& d_C       = this->d_C;

        const T                    alpha = make_DataType<T>(1.0);
        const T                    beta  = make_DataType<T>(0.0);
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                 badOp = static_cast<hipsparseOperation_t>(-1);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(nullptr,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            badOp,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            -1,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            -1,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            -1,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            -1,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            nullptr,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            nullptr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            nullptr,
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            nullptr,
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            nullptr,
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            nullptr,
                                            4,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            0,
                                            &beta,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            nullptr,
                                            d_C.data(),
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            nullptr,
                                            4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm)(handle,
                                            op,
                                            4,
                                            4,
                                            4,
                                            4,
                                            &alpha,
                                            descr,
                                            d_val.data(),
                                            d_row_ptr.data(),
                                            d_col_ind.data(),
                                            d_B.data(),
                                            4,
                                            &beta,
                                            d_C.data(),
                                            0),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm2)(nullptr,
                                             op,
                                             op,
                                             4,
                                             4,
                                             4,
                                             4,
                                             &alpha,
                                             descr,
                                             d_val.data(),
                                             d_row_ptr.data(),
                                             d_col_ind.data(),
                                             d_B.data(),
                                             4,
                                             &beta,
                                             d_C.data(),
                                             4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm2)(handle,
                                             badOp,
                                             op,
                                             4,
                                             4,
                                             4,
                                             4,
                                             &alpha,
                                             descr,
                                             d_val.data(),
                                             d_row_ptr.data(),
                                             d_col_ind.data(),
                                             d_B.data(),
                                             4,
                                             &beta,
                                             d_C.data(),
                                             4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrmm2)(handle,
                                             op,
                                             badOp,
                                             4,
                                             4,
                                             4,
                                             4,
                                             &alpha,
                                             descr,
                                             d_val.data(),
                                             d_row_ptr.data(),
                                             d_col_ind.data(),
                                             d_B.data(),
                                             4,
                                             &beta,
                                             d_C.data(),
                                             4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(CsrmmInvalidArgs, EachArgument)
    {
        using T = TypeParam;
        T one   = make_DataType<T>(1.0);

        expect_each_argument_checked("csrmm",
                                     HIPSPARSE_TYPED(TypeParam, csrmm),
                                     {},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
                                     4,
                                     4,
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->d_B.data(),
                                     4,
                                     &one,
                                     this->d_C.data(),
                                     4);
        expect_each_argument_checked("csrmm2",
                                     HIPSPARSE_TYPED(TypeParam, csrmm2),
                                     {},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
                                     4,
                                     4,
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->d_B.data(),
                                     4,
                                     &one,
                                     this->d_C.data(),
                                     4);
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrmmInvalidArgs, EachArgument, Csrmm);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrmmInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
