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
    using hipsparse_simple_test::LocalMatDescr;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class BsrGebsrConversionInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t  handle;
        LocalMatDescr           descr;
        DeviceBuffer<int>       d_row_ptr;
        DeviceBuffer<int>       d_col_ind;
        DeviceBuffer<int>       d_out_ptr;
        DeviceBuffer<int>       d_out_ind;
        DeviceBuffer<T>         d_val;
        DeviceBuffer<T>         d_out_val;
        DeviceBuffer<std::byte> d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_out_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_out_ind.allocate(4));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_out_val.allocate(16));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(BsrGebsrConversionInvalidArgs);

    TYPED_TEST_P(BsrGebsrConversionInvalidArgs, BsrAndGebsr)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_out_ptr = this->d_out_ptr;
        auto& d_out_ind = this->d_out_ind;
        auto& d_val     = this->d_val;
        auto& d_out_val = this->d_out_val;
        auto& d_buf     = this->d_buf;

        const hipsparseDirection_t dir     = HIPSPARSE_DIRECTION_ROW;
        const auto                 badDir  = static_cast<hipsparseDirection_t>(-1);
        const auto                 badAct  = static_cast<hipsparseAction_t>(-1);
        const auto                 badBase = static_cast<hipsparseIndexBase_t>(-1);
        int                        nnzb    = 0;
        int                        bufInt  = 0;
        size_t                     bufSz   = 0;

        ASSERT_EQ(hipsparseXcsr2bsrNnz(nullptr,
                                       dir,
                                       4,
                                       4,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       badDir,
                                       4,
                                       4,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       dir,
                                       -1,
                                       4,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       dir,
                                       4,
                                       -1,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       dir,
                                       4,
                                       4,
                                       nullptr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       dir,
                                       4,
                                       4,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       0,
                                       descr,
                                       d_out_ptr.data(),
                                       &nnzb),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2bsrNnz(handle,
                                       dir,
                                       4,
                                       4,
                                       descr,
                                       d_row_ptr.data(),
                                       d_col_ind.data(),
                                       2,
                                       descr,
                                       d_out_ptr.data(),
                                       nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2bsr)(nullptr,
                                              dir,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2bsr)(handle,
                                              badDir,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2bsr)(handle,
                                              dir,
                                              -1,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2bsr)(handle,
                                              dir,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              0,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, bsr2csr)(nullptr,
                                              dir,
                                              2,
                                              2,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsr2csr)(handle,
                                              badDir,
                                              2,
                                              2,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsr2csr)(handle,
                                              dir,
                                              -1,
                                              2,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              2,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, bsr2csr)(handle,
                                              dir,
                                              2,
                                              2,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              0,
                                              descr,
                                              d_out_val.data(),
                                              d_out_ptr.data(),
                                              d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr_bufferSize)(nullptr,
                                                           dir,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           2,
                                                           2,
                                                           &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr_bufferSize)(handle,
                                                           badDir,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           2,
                                                           2,
                                                           &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr_bufferSize)(handle,
                                                           dir,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           0,
                                                           2,
                                                           &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr_bufferSize)(handle,
                                                           dir,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           2,
                                                           2,
                                                           nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2gebsrNnz(nullptr,
                                         dir,
                                         4,
                                         4,
                                         descr,
                                         d_row_ptr.data(),
                                         d_col_ind.data(),
                                         descr,
                                         d_out_ptr.data(),
                                         2,
                                         2,
                                         &nnzb,
                                         d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2gebsrNnz(handle,
                                         dir,
                                         4,
                                         4,
                                         descr,
                                         d_row_ptr.data(),
                                         d_col_ind.data(),
                                         descr,
                                         d_out_ptr.data(),
                                         2,
                                         2,
                                         nullptr,
                                         d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr)(nullptr,
                                                dir,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                descr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data(),
                                                2,
                                                2,
                                                d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2gebsr)(handle,
                                                badDir,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                descr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data(),
                                                2,
                                                2,
                                                d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2csr)(nullptr,
                                                dir,
                                                2,
                                                2,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                2,
                                                2,
                                                descr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2csr)(handle,
                                                badDir,
                                                2,
                                                2,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                2,
                                                2,
                                                descr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2csr)(handle,
                                                dir,
                                                2,
                                                2,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                0,
                                                2,
                                                descr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsr_bufferSize)(nullptr,
                                                             dir,
                                                             2,
                                                             2,
                                                             2,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             2,
                                                             2,
                                                             2,
                                                             2,
                                                             &bufInt),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsr_bufferSize)(handle,
                                                             badDir,
                                                             2,
                                                             2,
                                                             2,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             2,
                                                             2,
                                                             2,
                                                             2,
                                                             &bufInt),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsr_bufferSize)(handle,
                                                             dir,
                                                             2,
                                                             2,
                                                             2,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             2,
                                                             2,
                                                             2,
                                                             2,
                                                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXgebsr2gebsrNnz(nullptr,
                                           dir,
                                           2,
                                           2,
                                           2,
                                           descr,
                                           d_row_ptr.data(),
                                           d_col_ind.data(),
                                           2,
                                           2,
                                           descr,
                                           d_out_ptr.data(),
                                           2,
                                           2,
                                           &nnzb,
                                           d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXgebsr2gebsrNnz(handle,
                                           dir,
                                           2,
                                           2,
                                           2,
                                           descr,
                                           d_row_ptr.data(),
                                           d_col_ind.data(),
                                           2,
                                           2,
                                           descr,
                                           d_out_ptr.data(),
                                           2,
                                           2,
                                           nullptr,
                                           d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsr)(nullptr,
                                                  dir,
                                                  2,
                                                  2,
                                                  2,
                                                  descr,
                                                  d_val.data(),
                                                  d_row_ptr.data(),
                                                  d_col_ind.data(),
                                                  2,
                                                  2,
                                                  descr,
                                                  d_out_val.data(),
                                                  d_out_ptr.data(),
                                                  d_out_ind.data(),
                                                  2,
                                                  2,
                                                  d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gebsr2gebsc_bufferSize)(
                nullptr, 2, 2, 2, d_val.data(), d_row_ptr.data(), d_col_ind.data(), 2, 2, &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gebsr2gebsc_bufferSize)(
                handle, -1, 2, 2, d_val.data(), d_row_ptr.data(), d_col_ind.data(), 2, 2, &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gebsr2gebsc_bufferSize)(
                handle, 2, 2, 2, d_val.data(), d_row_ptr.data(), d_col_ind.data(), 0, 2, &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gebsr2gebsc_bufferSize)(
                handle, 2, 2, 2, d_val.data(), d_row_ptr.data(), d_col_ind.data(), 2, 2, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsc)(nullptr,
                                                  2,
                                                  2,
                                                  2,
                                                  d_val.data(),
                                                  d_row_ptr.data(),
                                                  d_col_ind.data(),
                                                  2,
                                                  2,
                                                  d_out_val.data(),
                                                  d_out_ind.data(),
                                                  d_out_ptr.data(),
                                                  HIPSPARSE_ACTION_NUMERIC,
                                                  HIPSPARSE_INDEX_BASE_ZERO,
                                                  d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsc)(handle,
                                                  2,
                                                  2,
                                                  2,
                                                  d_val.data(),
                                                  d_row_ptr.data(),
                                                  d_col_ind.data(),
                                                  2,
                                                  2,
                                                  d_out_val.data(),
                                                  d_out_ind.data(),
                                                  d_out_ptr.data(),
                                                  badAct,
                                                  HIPSPARSE_INDEX_BASE_ZERO,
                                                  d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gebsr2gebsc)(handle,
                                                  2,
                                                  2,
                                                  2,
                                                  d_val.data(),
                                                  d_row_ptr.data(),
                                                  d_col_ind.data(),
                                                  2,
                                                  2,
                                                  d_out_val.data(),
                                                  d_out_ind.data(),
                                                  d_out_ptr.data(),
                                                  HIPSPARSE_ACTION_NUMERIC,
                                                  badBase,
                                                  d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(BsrGebsrConversionInvalidArgs, EachArgument)
    {
        int    result          = 0;
        int    buffer_size_int = 0;
        size_t buffer_size     = 0;

        expect_each_argument_checked("bsr2csr",
                                     HIPSPARSE_TYPED(TypeParam, bsr2csr),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data());
        expect_each_argument_checked("hipsparseXcsr2bsrNnz",
                                     hipsparseXcsr2bsrNnz,
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data());
        expect_each_argument_checked("csr2bsr",
                                     HIPSPARSE_TYPED(TypeParam, csr2bsr),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data());
        expect_each_argument_checked("csr2gebsr_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, csr2gebsr_bufferSize),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     &buffer_size);
        expect_each_argument_checked("hipsparseXcsr2gebsrNnz",
                                     hipsparseXcsr2gebsrNnz,
                                     {/* pbuffer */ 12},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     2,
                                     2,
                                     this->d_out_ind.data(),
                                     this->d_buf.data());
        expect_each_argument_checked("csr2gebsr",
                                     HIPSPARSE_TYPED(TypeParam, csr2gebsr),
                                     {/* pbuffer */ 14},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data(),
                                     2,
                                     2,
                                     this->d_buf.data());
        expect_each_argument_checked("gebsr2csr",
                                     HIPSPARSE_TYPED(TypeParam, gebsr2csr),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data());
        expect_each_argument_checked("gebsr2gebsc_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, gebsr2gebsc_bufferSize),
                                     {},
                                     this->handle,
                                     2,
                                     2,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     &buffer_size);
        expect_each_argument_checked("gebsr2gebsc",
                                     HIPSPARSE_TYPED(TypeParam, gebsr2gebsc),
                                     {},
                                     this->handle,
                                     2,
                                     2,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     this->d_val.data(),
                                     this->d_out_ind.data(),
                                     this->d_out_ptr.data(),
                                     HIPSPARSE_ACTION_NUMERIC,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     this->d_buf.data());
        expect_each_argument_checked("gebsr2gebsr_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, gebsr2gebsr_bufferSize),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     2,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     2,
                                     2,
                                     &buffer_size_int);
        expect_each_argument_checked("hipsparseXgebsr2gebsrNnz",
                                     hipsparseXgebsr2gebsrNnz,
                                     {/* buffer */ 15},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     2,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     2,
                                     2,
                                     &result,
                                     this->d_buf.data());
        expect_each_argument_checked("gebsr2gebsr",
                                     HIPSPARSE_TYPED(TypeParam, gebsr2gebsr),
                                     {/* buffer */ 17},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     2,
                                     2,
                                     2,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     2,
                                     2,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data(),
                                     2,
                                     2,
                                     this->d_buf.data());
    }

    // Known bug: rocsparse_csr2gebsr_nnz uses the temporary buffer without checking it for null,
    // which crashes the process.
    TYPED_TEST_P(BsrGebsrConversionInvalidArgs, CsrToGebsrNnzNullBuffer_known_bug)
    {
        int nnzb = 0;
        ASSERT_EQ(hipsparseXcsr2gebsrNnz(this->handle,
                                         HIPSPARSE_DIRECTION_ROW,
                                         4,
                                         4,
                                         this->descr,
                                         this->d_row_ptr.data(),
                                         this->d_col_ind.data(),
                                         this->descr,
                                         this->d_out_ptr.data(),
                                         2,
                                         2,
                                         &nnzb,
                                         nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrGebsrConversionInvalidArgs,
                                CsrToGebsrNnzNullBuffer_known_bug,
                                EachArgument,
                                BsrAndGebsr);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrGebsrConversionInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
