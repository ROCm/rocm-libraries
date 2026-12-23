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
    class SortPermuteInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t  handle;
        LocalMatDescr           descr;
        DeviceBuffer<int>       d_row_ptr;
        DeviceBuffer<int>       d_col_ind;
        DeviceBuffer<int>       d_perm;
        DeviceBuffer<T>         d_val;
        DeviceBuffer<std::byte> d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_perm.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(SortPermuteInvalidArgs);

    TYPED_TEST_P(SortPermuteInvalidArgs, SortAndPermute)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_perm    = this->d_perm;
        auto& d_val     = this->d_val;
        auto& d_buf     = this->d_buf;

        size_t bufSz = 0;

        ASSERT_EQ(hipsparseCreateIdentityPermutation(nullptr, 4, d_perm.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateIdentityPermutation(handle, -1, d_perm.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateIdentityPermutation(handle, 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcsrsort_bufferSizeExt(
                      nullptr, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort_bufferSizeExt(
                      handle, -1, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort_bufferSizeExt(
                      handle, 4, -1, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort_bufferSizeExt(
                      handle, 4, 4, -1, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort_bufferSizeExt(
                      handle, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort(nullptr,
                                    4,
                                    4,
                                    4,
                                    descr,
                                    d_row_ptr.data(),
                                    d_col_ind.data(),
                                    d_perm.data(),
                                    d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrsort(handle,
                                    4,
                                    4,
                                    4,
                                    nullptr,
                                    d_row_ptr.data(),
                                    d_col_ind.data(),
                                    d_perm.data(),
                                    d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcsrsort(
                handle, 4, 4, 4, descr, nullptr, d_col_ind.data(), d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcsrsort(
                handle, 4, 4, 4, descr, d_row_ptr.data(), nullptr, d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcscsort_bufferSizeExt(
                      nullptr, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcscsort_bufferSizeExt(
                      handle, -1, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcscsort_bufferSizeExt(
                      handle, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcscsort(nullptr,
                                    4,
                                    4,
                                    4,
                                    descr,
                                    d_row_ptr.data(),
                                    d_col_ind.data(),
                                    d_perm.data(),
                                    d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcscsort(handle,
                                    4,
                                    4,
                                    4,
                                    nullptr,
                                    d_row_ptr.data(),
                                    d_col_ind.data(),
                                    d_perm.data(),
                                    d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcoosort_bufferSizeExt(
                      nullptr, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoosort_bufferSizeExt(
                      handle, -1, 4, 4, d_row_ptr.data(), d_col_ind.data(), &bufSz),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoosort_bufferSizeExt(
                      handle, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcoosortByRow(
                nullptr, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcoosortByRow(
                handle, -1, 4, 4, d_row_ptr.data(), d_col_ind.data(), d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcoosortByColumn(
                nullptr, 4, 4, 4, d_row_ptr.data(), d_col_ind.data(), d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseXcoosortByColumn(
                handle, -1, 4, 4, d_row_ptr.data(), d_col_ind.data(), d_perm.data(), d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);

        csru2csrInfo_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsru2csrInfo(&info));
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                nullptr, 4, 4, 4, d_val.data(), d_row_ptr.data(), d_col_ind.data(), info, &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                handle, -1, 4, 4, d_val.data(), d_row_ptr.data(), d_col_ind.data(), info, &bufSz),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                handle, 4, 4, 4, d_val.data(), d_row_ptr.data(), d_col_ind.data(), info, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr)(nullptr,
                                               4,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr)(handle,
                                               4,
                                               4,
                                               4,
                                               nullptr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csru)(nullptr,
                                               4,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csru)(handle,
                                               4,
                                               4,
                                               4,
                                               nullptr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsru2csrInfo(info));
    }

    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(SortPermuteInvalidArgs, EachArgument)
    {
        size_t buffer_size = 0;

        csru2csrInfo_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsru2csrInfo(&info));

        expect_each_argument_checked("hipsparseXcoosort_bufferSizeExt",
                                     hipsparseXcoosort_bufferSizeExt,
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_col_ind.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("hipsparseXcoosortByRow",
                                     hipsparseXcoosortByRow,
                                     {/* P */ 6},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_col_ind.data(),
                                     this->d_col_ind.data(),
                                     this->d_perm.data(),
                                     this->d_buf.data());
        expect_each_argument_checked("hipsparseXcoosortByColumn",
                                     hipsparseXcoosortByColumn,
                                     {/* P */ 6},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_col_ind.data(),
                                     this->d_col_ind.data(),
                                     this->d_perm.data(),
                                     this->d_buf.data());
        expect_each_argument_checked("hipsparseXcscsort_bufferSizeExt",
                                     hipsparseXcscsort_bufferSizeExt,
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("hipsparseXcscsort",
                                     hipsparseXcscsort,
                                     {/* P */ 7},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->d_perm.data(),
                                     this->d_buf.data());
        expect_each_argument_checked("csr2csru",
                                     HIPSPARSE_TYPED(TypeParam, csr2csru),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     this->d_buf.data());
        expect_each_argument_checked("hipsparseXcsrsort_bufferSizeExt",
                                     hipsparseXcsrsort_bufferSizeExt,
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     &buffer_size);
        expect_each_argument_checked("hipsparseXcsrsort",
                                     hipsparseXcsrsort,
                                     {/* P */ 7},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->d_perm.data(),
                                     this->d_buf.data());
        expect_each_argument_checked("csru2csr_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, csru2csr_bufferSizeExt),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     &buffer_size);
        expect_each_argument_checked("csru2csr",
                                     HIPSPARSE_TYPED(TypeParam, csru2csr),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     this->d_buf.data());

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsru2csrInfo(info));
    }

    // An empty matrix needs no arrays, but a non-zero count is still invalid for it.
    TYPED_TEST_P(SortPermuteInvalidArgs, CsruEmptyMatrix)
    {
        using T            = TypeParam;
        size_t buffer_size = 0;

        const int sizes[][2] = {{0, 4}, {4, 0}};
        for(const auto& size : sizes)
        {
            const int m = size[0];
            const int n = size[1];
            SCOPED_TRACE(::testing::Message() << "m=" << m << " n=" << n);
            ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                          this->handle, m, n, 0, nullptr, nullptr, nullptr, nullptr, &buffer_size),
                      HIPSPARSE_STATUS_SUCCESS);
            ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr)(this->handle,
                                                   m,
                                                   n,
                                                   0,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   this->d_buf.data()),
                      HIPSPARSE_STATUS_SUCCESS);
            ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csru)(this->handle,
                                                   m,
                                                   n,
                                                   0,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   this->d_buf.data()),
                      HIPSPARSE_STATUS_SUCCESS);
        }

        ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                      this->handle, 0, 4, 0, nullptr, nullptr, nullptr, nullptr, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr_bufferSizeExt)(
                      this->handle, 0, 4, 4, nullptr, nullptr, nullptr, nullptr, &buffer_size),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csru2csr)(this->handle,
                                               0,
                                               4,
                                               4,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               this->d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csru)(this->handle,
                                               0,
                                               4,
                                               4,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               this->d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    REGISTER_TYPED_TEST_SUITE_P(SortPermuteInvalidArgs,
                                CsruEmptyMatrix,
                                EachArgument,
                                SortAndPermute);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SortPermuteInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
