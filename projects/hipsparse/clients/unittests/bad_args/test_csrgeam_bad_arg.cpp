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
    class CsrgeamInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t               handle;
        hipsparse_simple_test::LocalMatDescr descr;
        DeviceBuffer<int>                    d_row_ptr;
        DeviceBuffer<int>                    d_col_ind;
        DeviceBuffer<T>                      d_val;
        DeviceBuffer<int>                    d_row_ptr_c;
        DeviceBuffer<int>                    d_col_ind_c;
        DeviceBuffer<T>                      d_val_c;
        DeviceBuffer<std::byte>              d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_row_ptr_c.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind_c.allocate(4));
            ASSERT_HIP_SUCCESS(d_val_c.allocate(4));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(CsrgeamInvalidArgs);

    TYPED_TEST_P(CsrgeamInvalidArgs, Csrgeam)
    {
        using T           = TypeParam;
        auto& handle      = this->handle;
        auto& descr       = this->descr;
        auto& d_row_ptr   = this->d_row_ptr;
        auto& d_col_ind   = this->d_col_ind;
        auto& d_val       = this->d_val;
        auto& d_row_ptr_c = this->d_row_ptr_c;
        auto& d_col_ind_c = this->d_col_ind_c;
        auto& d_val_c     = this->d_val_c;
        auto& d_buf       = this->d_buf;

        const T alpha = make_DataType<T>(1.0);
        const T beta  = make_DataType<T>(1.0);
        int     nnzC  = 0;

        ASSERT_EQ(hipsparseXcsrgeamNnz(nullptr,
                                       4,
                                       4,
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       d_row_ptr_c.data(),
                                       &nnzC),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgeamNnz(handle,
                                       -1,
                                       4,
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       d_row_ptr_c.data(),
                                       &nnzC),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgeamNnz(handle,
                                       4,
                                       -1,
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       d_row_ptr_c.data(),
                                       &nnzC),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgeamNnz(handle,
                                       4,
                                       4,
                                       nullptr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       d_row_ptr_c.data(),
                                       &nnzC),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgeamNnz(handle,
                                       4,
                                       4,
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       4,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       descr,
                                       d_row_ptr_c.data(),
                                       nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam)(nullptr,
                                              4,
                                              4,
                                              &alpha,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              &beta,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              descr,
                                              d_val_c.data(),
                                              d_row_ptr_c.data(),
                                              d_col_ind_c.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam)(handle,
                                              -1,
                                              4,
                                              &alpha,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              &beta,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              descr,
                                              d_val_c.data(),
                                              d_row_ptr_c.data(),
                                              d_col_ind_c.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam)(handle,
                                              4,
                                              4,
                                              nullptr,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              nullptr,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              descr,
                                              d_val_c.data(),
                                              d_row_ptr_c.data(),
                                              d_col_ind_c.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcsrgeam2Nnz(nullptr,
                                        4,
                                        4,
                                        descr,
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        d_row_ptr_c.data(),
                                        &nnzC,
                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgeam2Nnz(handle,
                                        4,
                                        4,
                                        descr,
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        d_row_ptr_c.data(),
                                        nullptr,
                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam2)(nullptr,
                                               4,
                                               4,
                                               &alpha,
                                               descr,
                                               4,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &beta,
                                               descr,
                                               4,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               descr,
                                               d_val_c.data(),
                                               d_row_ptr_c.data(),
                                               d_col_ind_c.data(),
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    TYPED_TEST_P(CsrgeamInvalidArgs, Csrgeam2BufferSize)
    {
        using T           = TypeParam;
        auto& handle      = this->handle;
        auto& descr       = this->descr;
        auto& d_row_ptr   = this->d_row_ptr;
        auto& d_col_ind   = this->d_col_ind;
        auto& d_val       = this->d_val;
        auto& d_row_ptr_c = this->d_row_ptr_c;
        auto& d_col_ind_c = this->d_col_ind_c;
        auto& d_val_c     = this->d_val_c;

        const T alpha   = make_DataType<T>(1.0);
        const T beta    = make_DataType<T>(1.0);
        size_t  bufSize = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam2_bufferSizeExt)(nullptr,
                                                             4,
                                                             4,
                                                             &alpha,
                                                             descr,
                                                             4,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             &beta,
                                                             descr,
                                                             4,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             descr,
                                                             d_val_c.data(),
                                                             d_row_ptr_c.data(),
                                                             d_col_ind_c.data(),
                                                             &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgeam2_bufferSizeExt)(handle,
                                                             4,
                                                             4,
                                                             &alpha,
                                                             descr,
                                                             4,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             &beta,
                                                             descr,
                                                             4,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             descr,
                                                             d_val_c.data(),
                                                             d_row_ptr_c.data(),
                                                             d_col_ind_c.data(),
                                                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(CsrgeamInvalidArgs, EachArgument)
    {
        using T            = TypeParam;
        T      one         = make_DataType<T>(1.0);
        int    result      = 0;
        size_t buffer_size = 0;

        expect_each_argument_checked("hipsparseXcsrgeamNnz",
                                     hipsparseXcsrgeamNnz,
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     4,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     2,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_row_ptr_c.data(),
                                     &result);
        expect_each_argument_checked("csrgeam",
                                     HIPSPARSE_TYPED(TypeParam, csrgeam),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     &one,
                                     this->descr,
                                     4,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_val_c.data(),
                                     this->d_row_ptr_c.data(),
                                     this->d_col_ind_c.data());
        expect_each_argument_checked("csrgeam2_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, csrgeam2_bufferSizeExt),
                                     {/* alpha */ 3,
                                      /* csrSortedValA */ 6,
                                      /* csrSortedRowPtrA */ 7,
                                      /* csrSortedColIndA */ 8,
                                      /* beta */ 9,
                                      /* csrSortedValB */ 12,
                                      /* csrSortedRowPtrB */ 13,
                                      /* csrSortedColIndB */ 14,
                                      /* csrSortedValC */ 16,
                                      /* csrSortedRowPtrC */ 17,
                                      /* csrSortedColIndC */ 18},
                                     this->handle,
                                     4,
                                     4,
                                     &one,
                                     this->descr,
                                     4,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("hipsparseXcsrgeam2Nnz",
                                     hipsparseXcsrgeam2Nnz,
                                     {/* workspace */ 14},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     4,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     2,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_row_ptr_c.data(),
                                     &result,
                                     this->d_buf.data());
        expect_each_argument_checked("csrgeam2",
                                     HIPSPARSE_TYPED(TypeParam, csrgeam2),
                                     {/* pBuffer */ 19},
                                     this->handle,
                                     4,
                                     4,
                                     &one,
                                     this->descr,
                                     4,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_val_c.data(),
                                     this->d_row_ptr_c.data(),
                                     this->d_col_ind_c.data(),
                                     this->d_buf.data());
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrgeamInvalidArgs, EachArgument, Csrgeam, Csrgeam2BufferSize);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrgeamInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
