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
#include <string>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::expect_each_argument_checked;
    using hipsparse_simple_test::LocalMatDescr;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class CompressInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t  handle;
        LocalMatDescr           descr;
        DeviceBuffer<int>       d_row_ptr;
        DeviceBuffer<int>       d_col_ind;
        DeviceBuffer<int>       d_out_ptr;
        DeviceBuffer<int>       d_out_ind;
        DeviceBuffer<int>       d_nnz_per_row;
        DeviceBuffer<T>         d_val;
        DeviceBuffer<T>         d_out_val;
        DeviceBuffer<T>         d_dense;
        DeviceBuffer<std::byte> d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_out_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_out_ind.allocate(4));
            ASSERT_HIP_SUCCESS(d_nnz_per_row.copy_from_host({1, 1, 1, 1}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_out_val.allocate(16));
            ASSERT_HIP_SUCCESS(d_dense.allocate(16));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    template <typename T>
    class PruneInvalidArgs : public CompressInvalidArgs<T>
    {
    };

    TYPED_TEST_SUITE_P(CompressInvalidArgs);

    TYPED_TEST_P(CompressInvalidArgs, Compress)
    {
        using T             = TypeParam;
        auto& handle        = this->handle;
        auto& descr         = this->descr;
        auto& d_row_ptr     = this->d_row_ptr;
        auto& d_col_ind     = this->d_col_ind;
        auto& d_out_ptr     = this->d_out_ptr;
        auto& d_out_ind     = this->d_out_ind;
        auto& d_nnz_per_row = this->d_nnz_per_row;
        auto& d_val         = this->d_val;
        auto& d_out_val     = this->d_out_val;

        int    nnzC   = 0;
        size_t bufSz  = 0;
        T      thresh = make_DataType<T>(0.5);

        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(nullptr,
                                                   4,
                                                   descr,
                                                   d_val.data(),
                                                   d_row_ptr.data(),
                                                   d_nnz_per_row.data(),
                                                   &nnzC,
                                                   make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(handle,
                                                   -1,
                                                   descr,
                                                   d_val.data(),
                                                   d_row_ptr.data(),
                                                   d_nnz_per_row.data(),
                                                   &nnzC,
                                                   make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(handle,
                                                   4,
                                                   nullptr,
                                                   d_val.data(),
                                                   d_row_ptr.data(),
                                                   d_nnz_per_row.data(),
                                                   &nnzC,
                                                   make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(handle,
                                                   4,
                                                   descr,
                                                   d_val.data(),
                                                   d_row_ptr.data(),
                                                   d_nnz_per_row.data(),
                                                   nullptr,
                                                   make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(handle,
                                                   4,
                                                   descr,
                                                   d_val.data(),
                                                   d_row_ptr.data(),
                                                   d_nnz_per_row.data(),
                                                   &nnzC,
                                                   make_DataType<T>(-1.0)),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csr_compress)(nullptr,
                                                       4,
                                                       4,
                                                       descr,
                                                       d_val.data(),
                                                       d_col_ind.data(),
                                                       d_row_ptr.data(),
                                                       4,
                                                       d_nnz_per_row.data(),
                                                       d_out_val.data(),
                                                       d_out_ind.data(),
                                                       d_out_ptr.data(),
                                                       make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csr_compress)(handle,
                                                       -1,
                                                       4,
                                                       descr,
                                                       d_val.data(),
                                                       d_col_ind.data(),
                                                       d_row_ptr.data(),
                                                       4,
                                                       d_nnz_per_row.data(),
                                                       d_out_val.data(),
                                                       d_out_ind.data(),
                                                       d_out_ptr.data(),
                                                       make_DataType<T>(0.5)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csr_compress)(handle,
                                                       4,
                                                       4,
                                                       descr,
                                                       d_val.data(),
                                                       d_col_ind.data(),
                                                       d_row_ptr.data(),
                                                       4,
                                                       d_nnz_per_row.data(),
                                                       d_out_val.data(),
                                                       d_out_ind.data(),
                                                       d_out_ptr.data(),
                                                       make_DataType<T>(-1.0)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TYPED_TEST_SUITE_P(PruneInvalidArgs);

    TYPED_TEST_P(PruneInvalidArgs, Prune)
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
        auto& d_dense   = this->d_dense;
        auto& d_buf     = this->d_buf;

        int    nnzC   = 0;
        size_t bufSz  = 0;
        T      thresh = make_DataType<T>(0.5);

        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr_bufferSize)(nullptr,
                                                                     4,
                                                                     4,
                                                                     d_dense.data(),
                                                                     4,
                                                                     &thresh,
                                                                     descr,
                                                                     d_out_val.data(),
                                                                     d_out_ptr.data(),
                                                                     d_out_ind.data(),
                                                                     &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr_bufferSize)(handle,
                                                                     -1,
                                                                     4,
                                                                     d_dense.data(),
                                                                     4,
                                                                     &thresh,
                                                                     descr,
                                                                     d_out_val.data(),
                                                                     d_out_ptr.data(),
                                                                     d_out_ind.data(),
                                                                     &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr_bufferSize)(handle,
                                                                     4,
                                                                     4,
                                                                     d_dense.data(),
                                                                     3,
                                                                     &thresh,
                                                                     descr,
                                                                     d_out_val.data(),
                                                                     d_out_ptr.data(),
                                                                     d_out_ind.data(),
                                                                     &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr_bufferSize)(handle,
                                                                     4,
                                                                     4,
                                                                     d_dense.data(),
                                                                     4,
                                                                     &thresh,
                                                                     descr,
                                                                     d_out_val.data(),
                                                                     d_out_ptr.data(),
                                                                     d_out_ind.data(),
                                                                     nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr_bufferSizeExt)(nullptr,
                                                                        4,
                                                                        4,
                                                                        d_dense.data(),
                                                                        4,
                                                                        &thresh,
                                                                        descr,
                                                                        d_out_val.data(),
                                                                        d_out_ptr.data(),
                                                                        d_out_ind.data(),
                                                                        &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnz)(nullptr,
                                                             4,
                                                             4,
                                                             d_dense.data(),
                                                             4,
                                                             &thresh,
                                                             descr,
                                                             d_out_ptr.data(),
                                                             &nnzC,
                                                             d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnz)(handle,
                                                             4,
                                                             4,
                                                             d_dense.data(),
                                                             4,
                                                             nullptr,
                                                             descr,
                                                             d_out_ptr.data(),
                                                             &nnzC,
                                                             d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnz)(handle,
                                                             4,
                                                             4,
                                                             d_dense.data(),
                                                             4,
                                                             &thresh,
                                                             descr,
                                                             d_out_ptr.data(),
                                                             nullptr,
                                                             d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr)(nullptr,
                                                          4,
                                                          4,
                                                          d_dense.data(),
                                                          4,
                                                          &thresh,
                                                          descr,
                                                          d_out_val.data(),
                                                          d_out_ptr.data(),
                                                          d_out_ind.data(),
                                                          d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csr)(handle,
                                                          4,
                                                          4,
                                                          d_dense.data(),
                                                          4,
                                                          nullptr,
                                                          descr,
                                                          d_out_val.data(),
                                                          d_out_ptr.data(),
                                                          d_out_ind.data(),
                                                          d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csr_bufferSize)(nullptr,
                                                                   4,
                                                                   4,
                                                                   4,
                                                                   descr,
                                                                   d_val.data(),
                                                                   d_row_ptr.data(),
                                                                   d_col_ind.data(),
                                                                   &thresh,
                                                                   descr,
                                                                   d_out_val.data(),
                                                                   d_out_ptr.data(),
                                                                   d_out_ind.data(),
                                                                   &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csr_bufferSize)(handle,
                                                                   -1,
                                                                   4,
                                                                   4,
                                                                   descr,
                                                                   d_val.data(),
                                                                   d_row_ptr.data(),
                                                                   d_col_ind.data(),
                                                                   &thresh,
                                                                   descr,
                                                                   d_out_val.data(),
                                                                   d_out_ptr.data(),
                                                                   d_out_ind.data(),
                                                                   &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csr_bufferSize)(handle,
                                                                   4,
                                                                   4,
                                                                   4,
                                                                   descr,
                                                                   d_val.data(),
                                                                   d_row_ptr.data(),
                                                                   d_col_ind.data(),
                                                                   &thresh,
                                                                   descr,
                                                                   d_out_val.data(),
                                                                   d_out_ptr.data(),
                                                                   d_out_ind.data(),
                                                                   nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csr_bufferSizeExt)(nullptr,
                                                                      4,
                                                                      4,
                                                                      4,
                                                                      descr,
                                                                      d_val.data(),
                                                                      d_row_ptr.data(),
                                                                      d_col_ind.data(),
                                                                      &thresh,
                                                                      descr,
                                                                      d_out_val.data(),
                                                                      d_out_ptr.data(),
                                                                      d_out_ind.data(),
                                                                      &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrNnz)(nullptr,
                                                           4,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           &thresh,
                                                           descr,
                                                           d_out_ptr.data(),
                                                           &nnzC,
                                                           d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrNnz)(handle,
                                                           4,
                                                           4,
                                                           4,
                                                           descr,
                                                           d_val.data(),
                                                           d_row_ptr.data(),
                                                           d_col_ind.data(),
                                                           nullptr,
                                                           descr,
                                                           d_out_ptr.data(),
                                                           &nnzC,
                                                           d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csr)(nullptr,
                                                        4,
                                                        4,
                                                        4,
                                                        descr,
                                                        d_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        &thresh,
                                                        descr,
                                                        d_out_val.data(),
                                                        d_out_ptr.data(),
                                                        d_out_ind.data(),
                                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        pruneInfo_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreatePruneInfo(&info));
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSize)(nullptr,
                                                                                 4,
                                                                                 4,
                                                                                 d_dense.data(),
                                                                                 4,
                                                                                 50.0f,
                                                                                 descr,
                                                                                 d_out_val.data(),
                                                                                 d_out_ptr.data(),
                                                                                 d_out_ind.data(),
                                                                                 info,
                                                                                 &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSize)(handle,
                                                                                 4,
                                                                                 4,
                                                                                 d_dense.data(),
                                                                                 4,
                                                                                 -1.0f,
                                                                                 descr,
                                                                                 d_out_val.data(),
                                                                                 d_out_ptr.data(),
                                                                                 d_out_ind.data(),
                                                                                 info,
                                                                                 &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSize)(handle,
                                                                                 4,
                                                                                 4,
                                                                                 d_dense.data(),
                                                                                 4,
                                                                                 101.0f,
                                                                                 descr,
                                                                                 d_out_val.data(),
                                                                                 d_out_ptr.data(),
                                                                                 d_out_ind.data(),
                                                                                 info,
                                                                                 &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSize)(handle,
                                                                                 4,
                                                                                 4,
                                                                                 d_dense.data(),
                                                                                 4,
                                                                                 50.0f,
                                                                                 descr,
                                                                                 d_out_val.data(),
                                                                                 d_out_ptr.data(),
                                                                                 d_out_ind.data(),
                                                                                 nullptr,
                                                                                 &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSize)(handle,
                                                                                 4,
                                                                                 4,
                                                                                 d_dense.data(),
                                                                                 4,
                                                                                 50.0f,
                                                                                 descr,
                                                                                 d_out_val.data(),
                                                                                 d_out_ptr.data(),
                                                                                 d_out_ind.data(),
                                                                                 info,
                                                                                 nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSizeExt)(nullptr,
                                                                              4,
                                                                              4,
                                                                              d_dense.data(),
                                                                              4,
                                                                              50.0f,
                                                                              descr,
                                                                              d_out_val.data(),
                                                                              d_out_ptr.data(),
                                                                              d_out_ind.data(),
                                                                              info,
                                                                              &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSizeExt)(handle,
                                                                              4,
                                                                              4,
                                                                              d_dense.data(),
                                                                              4,
                                                                              -1.0f,
                                                                              descr,
                                                                              d_out_val.data(),
                                                                              d_out_ptr.data(),
                                                                              d_out_ind.data(),
                                                                              info,
                                                                              &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSizeExt)(handle,
                                                                              4,
                                                                              4,
                                                                              d_dense.data(),
                                                                              4,
                                                                              101.0f,
                                                                              descr,
                                                                              d_out_val.data(),
                                                                              d_out_ptr.data(),
                                                                              d_out_ind.data(),
                                                                              info,
                                                                              &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSizeExt)(handle,
                                                                              4,
                                                                              4,
                                                                              d_dense.data(),
                                                                              4,
                                                                              50.0f,
                                                                              descr,
                                                                              d_out_val.data(),
                                                                              d_out_ptr.data(),
                                                                              d_out_ind.data(),
                                                                              nullptr,
                                                                              &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage_bufferSizeExt)(handle,
                                                                              4,
                                                                              4,
                                                                              d_dense.data(),
                                                                              4,
                                                                              50.0f,
                                                                              descr,
                                                                              d_out_val.data(),
                                                                              d_out_ptr.data(),
                                                                              d_out_ind.data(),
                                                                              info,
                                                                              nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnzByPercentage)(nullptr,
                                                                         4,
                                                                         4,
                                                                         d_dense.data(),
                                                                         4,
                                                                         50.0f,
                                                                         descr,
                                                                         d_out_ptr.data(),
                                                                         &nnzC,
                                                                         info,
                                                                         d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnzByPercentage)(handle,
                                                                         4,
                                                                         4,
                                                                         d_dense.data(),
                                                                         4,
                                                                         -1.0f,
                                                                         descr,
                                                                         d_out_ptr.data(),
                                                                         &nnzC,
                                                                         info,
                                                                         d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage)(nullptr,
                                                                      4,
                                                                      4,
                                                                      d_dense.data(),
                                                                      4,
                                                                      50.0f,
                                                                      descr,
                                                                      d_out_val.data(),
                                                                      d_out_ptr.data(),
                                                                      d_out_ind.data(),
                                                                      info,
                                                                      d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage_bufferSize)(nullptr,
                                                                               4,
                                                                               4,
                                                                               4,
                                                                               descr,
                                                                               d_val.data(),
                                                                               d_row_ptr.data(),
                                                                               d_col_ind.data(),
                                                                               50.0f,
                                                                               descr,
                                                                               d_out_val.data(),
                                                                               d_out_ptr.data(),
                                                                               d_out_ind.data(),
                                                                               info,
                                                                               &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage_bufferSize)(handle,
                                                                               4,
                                                                               4,
                                                                               4,
                                                                               descr,
                                                                               d_val.data(),
                                                                               d_row_ptr.data(),
                                                                               d_col_ind.data(),
                                                                               -1.0f,
                                                                               descr,
                                                                               d_out_val.data(),
                                                                               d_out_ptr.data(),
                                                                               d_out_ind.data(),
                                                                               info,
                                                                               &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage_bufferSize)(handle,
                                                                               4,
                                                                               4,
                                                                               4,
                                                                               descr,
                                                                               d_val.data(),
                                                                               d_row_ptr.data(),
                                                                               d_col_ind.data(),
                                                                               101.0f,
                                                                               descr,
                                                                               d_out_val.data(),
                                                                               d_out_ptr.data(),
                                                                               d_out_ind.data(),
                                                                               info,
                                                                               &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage_bufferSizeExt)(nullptr,
                                                                                  4,
                                                                                  4,
                                                                                  4,
                                                                                  descr,
                                                                                  d_val.data(),
                                                                                  d_row_ptr.data(),
                                                                                  d_col_ind.data(),
                                                                                  50.0f,
                                                                                  descr,
                                                                                  d_out_val.data(),
                                                                                  d_out_ptr.data(),
                                                                                  d_out_ind.data(),
                                                                                  info,
                                                                                  &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrNnzByPercentage)(nullptr,
                                                                       4,
                                                                       4,
                                                                       4,
                                                                       descr,
                                                                       d_val.data(),
                                                                       d_row_ptr.data(),
                                                                       d_col_ind.data(),
                                                                       50.0f,
                                                                       descr,
                                                                       d_out_ptr.data(),
                                                                       &nnzC,
                                                                       info,
                                                                       d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage)(nullptr,
                                                                    4,
                                                                    4,
                                                                    4,
                                                                    descr,
                                                                    d_val.data(),
                                                                    d_row_ptr.data(),
                                                                    d_col_ind.data(),
                                                                    50.0f,
                                                                    descr,
                                                                    d_out_val.data(),
                                                                    d_out_ptr.data(),
                                                                    d_out_ind.data(),
                                                                    info,
                                                                    d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyPruneInfo(info));
    }

    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(CompressInvalidArgs, EachArgument)
    {
        using T    = TypeParam;
        int result = 0;

        expect_each_argument_checked("csr2csr_compress",
                                     HIPSPARSE_TYPED(TypeParam, csr2csr_compress),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_col_ind.data(),
                                     this->d_row_ptr.data(),
                                     4,
                                     this->d_nnz_per_row.data(),
                                     this->d_out_val.data(),
                                     this->d_out_ind.data(),
                                     this->d_out_ptr.data(),
                                     make_DataType<T>(1.0));
        expect_each_argument_checked("nnz_compress",
                                     HIPSPARSE_TYPED(TypeParam, nnz_compress),
                                     {},
                                     this->handle,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_nnz_per_row.data(),
                                     &result,
                                     make_DataType<T>(1.0));
    }

    TYPED_TEST_P(CompressInvalidArgs, NegativeTolerance)
    {
        using T     = TypeParam;
        const T tol = make_DataType<T>(-1.0);
        int     nnz = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz_compress)(this->handle,
                                                   4,
                                                   this->descr,
                                                   this->d_val.data(),
                                                   this->d_row_ptr.data(),
                                                   this->d_nnz_per_row.data(),
                                                   &nnz,
                                                   tol),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csr_compress)(this->handle,
                                                       4,
                                                       4,
                                                       this->descr,
                                                       this->d_val.data(),
                                                       this->d_col_ind.data(),
                                                       this->d_row_ptr.data(),
                                                       4,
                                                       this->d_nnz_per_row.data(),
                                                       this->d_out_val.data(),
                                                       this->d_out_ind.data(),
                                                       this->d_out_ptr.data(),
                                                       tol),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    REGISTER_TYPED_TEST_SUITE_P(CompressInvalidArgs, NegativeTolerance, EachArgument, Compress);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CompressInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(PruneInvalidArgs, EachArgument)
    {
        using T            = TypeParam;
        T      one         = make_DataType<T>(1.0);
        int    result      = 0;
        size_t buffer_size = 0;

        pruneInfo_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreatePruneInfo(&info));

        expect_each_argument_checked("pruneCsr2csr_bufferSize",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csr_bufferSize),
                                     {/* csrValC */ 10, /* csrColIndC */ 12},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("pruneCsr2csr_bufferSizeExt",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csr_bufferSizeExt),
                                     {/* csrValC */ 10, /* csrColIndC */ 12},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("pruneCsr2csrNnz",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csrNnz),
                                     {/* buffer */ 12},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     &result,
                                     this->d_buf.data());
        expect_each_argument_checked("pruneCsr2csr",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csr),
                                     {/* buffer */ 13},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &one,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_out_ind.data(),
                                     this->d_buf.data());
        expect_each_argument_checked(
            "pruneCsr2csrByPercentage_bufferSize",
            HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csrByPercentage_bufferSize),
            {/* csrValC */ 10, /* csrColIndC */ 12},
            this->handle,
            4,
            4,
            4,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            50.0f,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            info,
            &buffer_size);
        expect_each_argument_checked(
            "pruneCsr2csrByPercentage_bufferSizeExt",
            HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csrByPercentage_bufferSizeExt),
            {/* csrValC */ 10, /* csrColIndC */ 12},
            this->handle,
            4,
            4,
            4,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            50.0f,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            info,
            &buffer_size);
        expect_each_argument_checked("pruneCsr2csrNnzByPercentage",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csrNnzByPercentage),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     50.0f,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     &result,
                                     info,
                                     this->d_buf.data());
        expect_each_argument_checked("pruneCsr2csrByPercentage",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneCsr2csrByPercentage),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     50.0f,
                                     this->descr,
                                     this->d_out_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_out_ind.data(),
                                     info,
                                     this->d_buf.data());
        expect_each_argument_checked("pruneDense2csr_bufferSize",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csr_bufferSize),
                                     {/* csrVal */ 7, /* csrColInd */ 9},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("pruneDense2csr_bufferSizeExt",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csr_bufferSizeExt),
                                     {/* csrVal */ 7, /* csrColInd */ 9},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("pruneDense2csrNnz",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csrNnz),
                                     {/* buffer */ 9},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     &result,
                                     this->d_buf.data());
        expect_each_argument_checked("pruneDense2csr",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csr),
                                     {/* buffer */ 10},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     &one,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_out_ind.data(),
                                     this->d_buf.data());
        expect_each_argument_checked(
            "pruneDense2csrByPercentage_bufferSize",
            HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csrByPercentage_bufferSize),
            {/* csrVal */ 7, /* csrColInd */ 9},
            this->handle,
            4,
            4,
            this->d_dense.data(),
            4,
            50.0f,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            info,
            &buffer_size);
        expect_each_argument_checked(
            "pruneDense2csrByPercentage_bufferSizeExt",
            HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csrByPercentage_bufferSizeExt),
            {/* csrVal */ 7, /* csrColInd */ 9},
            this->handle,
            4,
            4,
            this->d_dense.data(),
            4,
            50.0f,
            this->descr,
            this->d_val.data(),
            this->d_row_ptr.data(),
            this->d_col_ind.data(),
            info,
            &buffer_size);
        expect_each_argument_checked("pruneDense2csrNnzByPercentage",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csrNnzByPercentage),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     50.0f,
                                     this->descr,
                                     this->d_out_ptr.data(),
                                     &result,
                                     info,
                                     this->d_buf.data());
        expect_each_argument_checked("pruneDense2csrByPercentage",
                                     HIPSPARSE_TYPED_REAL(TypeParam, pruneDense2csrByPercentage),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dense.data(),
                                     4,
                                     50.0f,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_out_ind.data(),
                                     info,
                                     this->d_buf.data());

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyPruneInfo(info));
    }

    TYPED_TEST_P(PruneInvalidArgs, PercentageOutOfRange)
    {
        using T          = TypeParam;
        int         nnz  = 0;
        pruneInfo_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreatePruneInfo(&info));

        for(const T percentage : {static_cast<T>(-1), static_cast<T>(101)})
        {
            SCOPED_TRACE("percentage " + std::to_string(percentage));
            EXPECT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrNnzByPercentage)(this->handle,
                                                                           4,
                                                                           4,
                                                                           4,
                                                                           this->descr,
                                                                           this->d_val.data(),
                                                                           this->d_row_ptr.data(),
                                                                           this->d_col_ind.data(),
                                                                           percentage,
                                                                           this->descr,
                                                                           this->d_out_ptr.data(),
                                                                           &nnz,
                                                                           info,
                                                                           this->d_buf.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED_REAL(T, pruneCsr2csrByPercentage)(this->handle,
                                                                        4,
                                                                        4,
                                                                        4,
                                                                        this->descr,
                                                                        this->d_val.data(),
                                                                        this->d_row_ptr.data(),
                                                                        this->d_col_ind.data(),
                                                                        percentage,
                                                                        this->descr,
                                                                        this->d_out_val.data(),
                                                                        this->d_out_ptr.data(),
                                                                        this->d_out_ind.data(),
                                                                        info,
                                                                        this->d_buf.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrNnzByPercentage)(this->handle,
                                                                             4,
                                                                             4,
                                                                             this->d_dense.data(),
                                                                             4,
                                                                             percentage,
                                                                             this->descr,
                                                                             this->d_out_ptr.data(),
                                                                             &nnz,
                                                                             info,
                                                                             this->d_buf.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED_REAL(T, pruneDense2csrByPercentage)(this->handle,
                                                                          4,
                                                                          4,
                                                                          this->d_dense.data(),
                                                                          4,
                                                                          percentage,
                                                                          this->descr,
                                                                          this->d_out_val.data(),
                                                                          this->d_out_ptr.data(),
                                                                          this->d_out_ind.data(),
                                                                          info,
                                                                          this->d_buf.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyPruneInfo(info));
    }

    REGISTER_TYPED_TEST_SUITE_P(PruneInvalidArgs, PercentageOutOfRange, EachArgument, Prune);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   PruneInvalidArgs,
                                   hipsparse_simple_test::RealTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
