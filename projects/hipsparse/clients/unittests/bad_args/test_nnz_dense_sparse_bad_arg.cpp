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
    class NnzDenseSparseInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t handle;
        LocalMatDescr          descr;
        DeviceBuffer<int>      d_row_ptr;
        DeviceBuffer<int>      d_col_ind;
        DeviceBuffer<int>      d_out_ptr;
        DeviceBuffer<int>      d_out_ind;
        DeviceBuffer<int>      d_nnz_per_row;
        DeviceBuffer<T>        d_val;
        DeviceBuffer<T>        d_out_val;
        DeviceBuffer<T>        d_dense;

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
        }
    };

    TYPED_TEST_SUITE_P(NnzDenseSparseInvalidArgs);

    TYPED_TEST_P(NnzDenseSparseInvalidArgs, NnzAndDenseSparse)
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
        auto& d_dense       = this->d_dense;

        const hipsparseDirection_t dir    = HIPSPARSE_DIRECTION_ROW;
        const auto                 badDir = static_cast<hipsparseDirection_t>(-1);
        int                        total  = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      nullptr, dir, 4, 4, descr, d_dense.data(), 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, badDir, 4, 4, descr, d_dense.data(), 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, -1, 4, descr, d_dense.data(), 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, 4, -1, descr, d_dense.data(), 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, 4, 4, nullptr, d_dense.data(), 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, 4, 4, descr, nullptr, 4, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, 4, 4, descr, d_dense.data(), 3, d_nnz_per_row.data(), &total),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, nnz)(handle, dir, 4, 4, descr, d_dense.data(), 4, nullptr, &total),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, nnz)(
                      handle, dir, 4, 4, descr, d_dense.data(), 4, d_nnz_per_row.data(), nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(nullptr,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                -1,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                -1,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                nullptr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                nullptr,
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                3,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                nullptr,
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                nullptr,
                                                d_out_ptr.data(),
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                nullptr,
                                                d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csr)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ptr.data(),
                                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(nullptr,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                -1,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                -1,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                nullptr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                nullptr,
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                3,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                nullptr,
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                nullptr,
                                                d_out_ind.data(),
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                nullptr,
                                                d_out_ptr.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, dense2csc)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_dense.data(),
                                                4,
                                                d_nnz_per_row.data(),
                                                d_out_val.data(),
                                                d_out_ind.data(),
                                                nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(nullptr,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(handle,
                                                -1,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(handle,
                                                4,
                                                -1,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(handle,
                                                4,
                                                4,
                                                nullptr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(handle,
                                                4,
                                                4,
                                                descr,
                                                nullptr,
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csr2dense)(
                handle, 4, 4, descr, d_val.data(), nullptr, d_col_ind.data(), d_dense.data(), 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csr2dense)(
                handle, 4, 4, descr, d_val.data(), d_row_ptr.data(), nullptr, d_dense.data(), 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csr2dense)(
                handle, 4, 4, descr, d_val.data(), d_row_ptr.data(), d_col_ind.data(), nullptr, 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2dense)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_row_ptr.data(),
                                                d_col_ind.data(),
                                                d_dense.data(),
                                                3),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(nullptr,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(handle,
                                                -1,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(handle,
                                                4,
                                                -1,
                                                descr,
                                                d_val.data(),
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(handle,
                                                4,
                                                4,
                                                nullptr,
                                                d_val.data(),
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(handle,
                                                4,
                                                4,
                                                descr,
                                                nullptr,
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                4),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csc2dense)(
                handle, 4, 4, descr, d_val.data(), nullptr, d_row_ptr.data(), d_dense.data(), 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csc2dense)(
                handle, 4, 4, descr, d_val.data(), d_col_ind.data(), nullptr, d_dense.data(), 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csc2dense)(
                handle, 4, 4, descr, d_val.data(), d_col_ind.data(), d_row_ptr.data(), nullptr, 4),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csc2dense)(handle,
                                                4,
                                                4,
                                                descr,
                                                d_val.data(),
                                                d_col_ind.data(),
                                                d_row_ptr.data(),
                                                d_dense.data(),
                                                3),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(NnzDenseSparseInvalidArgs, EachArgument)
    {
        int result = 0;

        expect_each_argument_checked("csc2dense",
                                     HIPSPARSE_TYPED(TypeParam, csc2dense),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_col_ind.data(),
                                     this->d_row_ptr.data(),
                                     this->d_dense.data(),
                                     4);
        expect_each_argument_checked("csr2dense",
                                     HIPSPARSE_TYPED(TypeParam, csr2dense),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->d_dense.data(),
                                     4);
        expect_each_argument_checked("dense2csc",
                                     HIPSPARSE_TYPED(TypeParam, dense2csc),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_dense.data(),
                                     4,
                                     this->d_nnz_per_row.data(),
                                     this->d_val.data(),
                                     this->d_out_ind.data(),
                                     this->d_out_ptr.data());
        expect_each_argument_checked("dense2csr",
                                     HIPSPARSE_TYPED(TypeParam, dense2csr),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_dense.data(),
                                     4,
                                     this->d_nnz_per_row.data(),
                                     this->d_val.data(),
                                     this->d_out_ptr.data(),
                                     this->d_out_ind.data());
        expect_each_argument_checked("nnz",
                                     HIPSPARSE_TYPED(TypeParam, nnz),
                                     {},
                                     this->handle,
                                     HIPSPARSE_DIRECTION_ROW,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_dense.data(),
                                     4,
                                     this->d_nnz_per_row.data(),
                                     &result);
    }

    TYPED_TEST_P(NnzDenseSparseInvalidArgs, LeadingDimensionTooSmall)
    {
        using T = TypeParam;
        int nnz = 0;

        // The leading dimension must be at least the number of rows
        for(const int ld : {0, 3})
        {
            SCOPED_TRACE("leading dimension " + std::to_string(ld));
            EXPECT_EQ(HIPSPARSE_TYPED(T, nnz)(this->handle,
                                              HIPSPARSE_DIRECTION_ROW,
                                              4,
                                              4,
                                              this->descr,
                                              this->d_dense.data(),
                                              ld,
                                              this->d_nnz_per_row.data(),
                                              &nnz),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED(T, csr2dense)(this->handle,
                                                    4,
                                                    4,
                                                    this->descr,
                                                    this->d_val.data(),
                                                    this->d_row_ptr.data(),
                                                    this->d_col_ind.data(),
                                                    this->d_dense.data(),
                                                    ld),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED(T, csc2dense)(this->handle,
                                                    4,
                                                    4,
                                                    this->descr,
                                                    this->d_val.data(),
                                                    this->d_col_ind.data(),
                                                    this->d_row_ptr.data(),
                                                    this->d_dense.data(),
                                                    ld),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED(T, dense2csr)(this->handle,
                                                    4,
                                                    4,
                                                    this->descr,
                                                    this->d_dense.data(),
                                                    ld,
                                                    this->d_nnz_per_row.data(),
                                                    this->d_val.data(),
                                                    this->d_row_ptr.data(),
                                                    this->d_col_ind.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
            EXPECT_EQ(HIPSPARSE_TYPED(T, dense2csc)(this->handle,
                                                    4,
                                                    4,
                                                    this->descr,
                                                    this->d_dense.data(),
                                                    ld,
                                                    this->d_nnz_per_row.data(),
                                                    this->d_val.data(),
                                                    this->d_col_ind.data(),
                                                    this->d_row_ptr.data()),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(NnzDenseSparseInvalidArgs,
                                LeadingDimensionTooSmall,
                                EachArgument,
                                NnzAndDenseSparse);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   NnzDenseSparseInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
