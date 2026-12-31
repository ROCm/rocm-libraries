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
    class Csrsm2InvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(Csrsm2InvalidArgs);

    TYPED_TEST_P(Csrsm2InvalidArgs, Csrsm2)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_val     = this->d_val;
        auto& d_B       = this->d_B;
        auto& d_buf     = this->d_buf;

        csrsm2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrsm2Info(&info));

        const T                      alpha     = make_DataType<T>(1.0);
        const hipsparseOperation_t   op        = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                   badOp     = static_cast<hipsparseOperation_t>(-1);
        const hipsparseSolvePolicy_t policy    = HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
        const auto                   badPolicy = static_cast<hipsparseSolvePolicy_t>(-1);
        size_t                       bufSize   = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(nullptr,
                                                           0,
                                                           op,
                                                           op,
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
                                                           info,
                                                           policy,
                                                           &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(handle,
                                                           0,
                                                           badOp,
                                                           op,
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
                                                           info,
                                                           policy,
                                                           &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(handle,
                                                           0,
                                                           op,
                                                           badOp,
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
                                                           info,
                                                           policy,
                                                           &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(handle,
                                                           0,
                                                           op,
                                                           op,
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
                                                           info,
                                                           policy,
                                                           &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(handle,
                                                           0,
                                                           op,
                                                           op,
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
                                                           info,
                                                           badPolicy,
                                                           &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_bufferSizeExt)(handle,
                                                           0,
                                                           op,
                                                           op,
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
                                                           info,
                                                           policy,
                                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_analysis)(nullptr,
                                                      0,
                                                      op,
                                                      op,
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
                                                      info,
                                                      policy,
                                                      d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_analysis)(handle,
                                                      0,
                                                      op,
                                                      op,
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
                                                      policy,
                                                      d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_solve)(nullptr,
                                                   0,
                                                   op,
                                                   op,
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
                                                   info,
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrsm2_solve)(handle,
                                                   0,
                                                   op,
                                                   op,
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
                                                   info,
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        int position = 0;
        ASSERT_EQ(hipsparseXcsrsm2_zeroPivot(nullptr, info, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsm2_zeroPivot(handle, nullptr, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsm2_zeroPivot(handle, info, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrsm2Info(info));
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(Csrsm2InvalidArgs, EachArgument)
    {
        using T            = TypeParam;
        T      one         = make_DataType<T>(1.0);
        int    result      = 0;
        size_t buffer_size = 0;

        csrsm2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrsm2Info(&info));

        expect_each_argument_checked("hipsparseXcsrsm2_zeroPivot",
                                     hipsparseXcsrsm2_zeroPivot,
                                     {},
                                     this->handle,
                                     info,
                                     &result);
        expect_each_argument_checked("csrsm2_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, csrsm2_bufferSizeExt),
                                     {/* algo */ 1},
                                     this->handle,
                                     0,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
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
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     &buffer_size);
        expect_each_argument_checked("csrsm2_analysis",
                                     HIPSPARSE_TYPED(TypeParam, csrsm2_analysis),
                                     {/* algo */ 1},
                                     this->handle,
                                     0,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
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
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());
        expect_each_argument_checked("csrsm2_solve",
                                     HIPSPARSE_TYPED(TypeParam, csrsm2_solve),
                                     {/* algo */ 1},
                                     this->handle,
                                     0,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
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
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrsm2Info(info));
    }

    REGISTER_TYPED_TEST_SUITE_P(Csrsm2InvalidArgs, EachArgument, Csrsm2);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csrsm2InvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
