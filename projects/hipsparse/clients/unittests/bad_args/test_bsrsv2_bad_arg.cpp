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
    class Bsrsv2InvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(Bsrsv2InvalidArgs);

    TYPED_TEST_P(Bsrsv2InvalidArgs, Bsrsv2)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_bsr_val = this->d_bsr_val;
        auto& d_x       = this->d_x;
        auto& d_y       = this->d_y;
        auto& d_buf     = this->d_buf;

        bsrsv2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateBsrsv2Info(&info));

        const T                      alpha     = make_DataType<T>(1.0);
        const hipsparseDirection_t   dir       = HIPSPARSE_DIRECTION_ROW;
        const auto                   badDir    = static_cast<hipsparseDirection_t>(-1);
        const hipsparseOperation_t   op        = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                   badOp     = static_cast<hipsparseOperation_t>(-1);
        const hipsparseSolvePolicy_t policy    = HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
        const auto                   badPolicy = static_cast<hipsparseSolvePolicy_t>(-1);
        int                          bufSize   = 0;
        size_t                       bufSizeEx = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(nullptr,
                                                        dir,
                                                        op,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        info,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        badDir,
                                                        op,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        info,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        dir,
                                                        badOp,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        info,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        dir,
                                                        op,
                                                        -1,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        info,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        dir,
                                                        op,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        0,
                                                        info,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        dir,
                                                        op,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        nullptr,
                                                        &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSize)(handle,
                                                        dir,
                                                        op,
                                                        2,
                                                        2,
                                                        descr,
                                                        d_bsr_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        2,
                                                        info,
                                                        nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSizeExt)(nullptr,
                                                           dir,
                                                           op,
                                                           2,
                                                           2,
                                                           descr,
                                                           d_bsr_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           2,
                                                           info,
                                                           &bufSizeEx),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_bufferSizeExt)(handle,
                                                           dir,
                                                           op,
                                                           2,
                                                           2,
                                                           descr,
                                                           d_bsr_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           2,
                                                           info,
                                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_analysis)(nullptr,
                                                      dir,
                                                      op,
                                                      2,
                                                      2,
                                                      descr,
                                                      d_bsr_val.data(),
                                                      d_row_ptr.data(),
                                                      d_col_ind.data(),
                                                      2,
                                                      info,
                                                      policy,
                                                      d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_analysis)(handle,
                                                      dir,
                                                      op,
                                                      2,
                                                      2,
                                                      descr,
                                                      d_bsr_val.data(),
                                                      d_row_ptr.data(),
                                                      d_col_ind.data(),
                                                      2,
                                                      info,
                                                      badPolicy,
                                                      d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_solve)(nullptr,
                                                   dir,
                                                   op,
                                                   2,
                                                   2,
                                                   &alpha,
                                                   descr,
                                                   d_bsr_val.data(),
                                                   d_row_ptr.data(),
                                                   d_col_ind.data(),
                                                   2,
                                                   info,
                                                   d_x.data(),
                                                   d_y.data(),
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_solve)(handle,
                                                   dir,
                                                   op,
                                                   2,
                                                   2,
                                                   nullptr,
                                                   descr,
                                                   d_bsr_val.data(),
                                                   d_row_ptr.data(),
                                                   d_col_ind.data(),
                                                   2,
                                                   info,
                                                   d_x.data(),
                                                   d_y.data(),
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_solve)(handle,
                                                   dir,
                                                   op,
                                                   2,
                                                   2,
                                                   &alpha,
                                                   descr,
                                                   d_bsr_val.data(),
                                                   d_row_ptr.data(),
                                                   d_col_ind.data(),
                                                   2,
                                                   info,
                                                   nullptr,
                                                   d_y.data(),
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_solve)(handle,
                                                   dir,
                                                   op,
                                                   2,
                                                   2,
                                                   &alpha,
                                                   descr,
                                                   d_bsr_val.data(),
                                                   d_row_ptr.data(),
                                                   d_col_ind.data(),
                                                   2,
                                                   info,
                                                   d_x.data(),
                                                   nullptr,
                                                   policy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsrsv2_solve)(handle,
                                                   dir,
                                                   op,
                                                   2,
                                                   2,
                                                   &alpha,
                                                   descr,
                                                   d_bsr_val.data(),
                                                   d_row_ptr.data(),
                                                   d_col_ind.data(),
                                                   2,
                                                   info,
                                                   d_x.data(),
                                                   d_y.data(),
                                                   badPolicy,
                                                   d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        int position = 0;
        ASSERT_EQ(hipsparseXbsrsv2_zeroPivot(nullptr, info, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXbsrsv2_zeroPivot(handle, nullptr, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXbsrsv2_zeroPivot(handle, info, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyBsrsv2Info(info));
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(Bsrsv2InvalidArgs, EachArgument)
    {
        using T                = TypeParam;
        T      one             = make_DataType<T>(1.0);
        int    result          = 0;
        int    buffer_size_int = 0;
        size_t buffer_size     = 0;

        bsrsv2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateBsrsv2Info(&info));

        expect_each_argument_checked("hipsparseXbsrsv2_zeroPivot",
                                     hipsparseXbsrsv2_zeroPivot,
                                     {},
                                     this->handle,
                                     info,
                                     &result);
        expect_each_argument_checked("bsrsv2_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, bsrsv2_bufferSize),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     info,
                                     &buffer_size_int);
        expect_each_argument_checked("bsrsv2_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, bsrsv2_bufferSizeExt),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     info,
                                     &buffer_size);
        expect_each_argument_checked("bsrsv2_analysis",
                                     HIPSPARSE_TYPED(TypeParam, bsrsv2_analysis),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());
        expect_each_argument_checked("bsrsv2_solve",
                                     HIPSPARSE_TYPED(TypeParam, bsrsv2_solve),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     2,
                                     2,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     info,
                                     this->d_val.data(),
                                     this->d_x.data(),
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyBsrsv2Info(info));
    }

    REGISTER_TYPED_TEST_SUITE_P(Bsrsv2InvalidArgs, EachArgument, Bsrsv2);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Bsrsv2InvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
