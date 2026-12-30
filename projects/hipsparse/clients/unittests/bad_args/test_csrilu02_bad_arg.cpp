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
    class Csrilu02InvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t  handle;
        LocalMatDescr           descr;
        DeviceBuffer<int>       d_row_ptr;
        DeviceBuffer<int>       d_col_ind;
        DeviceBuffer<T>         d_val;
        DeviceBuffer<T>         d_bsr_val;
        DeviceBuffer<T>         d_ds;
        DeviceBuffer<T>         d_dl;
        DeviceBuffer<T>         d_d;
        DeviceBuffer<T>         d_du;
        DeviceBuffer<T>         d_dw;
        DeviceBuffer<T>         d_B;
        DeviceBuffer<std::byte> d_buf;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_bsr_val.allocate(8));
            ASSERT_HIP_SUCCESS(d_ds.allocate(16));
            ASSERT_HIP_SUCCESS(d_dl.allocate(16));
            ASSERT_HIP_SUCCESS(d_d.allocate(16));
            ASSERT_HIP_SUCCESS(d_du.allocate(16));
            ASSERT_HIP_SUCCESS(d_dw.allocate(16));
            ASSERT_HIP_SUCCESS(d_B.allocate(16));
            ASSERT_HIP_SUCCESS(d_buf.allocate(256));
        }
    };

    TYPED_TEST_SUITE_P(Csrilu02InvalidArgs);

    TYPED_TEST_P(Csrilu02InvalidArgs, Csrilu02)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_val     = this->d_val;
        auto& d_buf     = this->d_buf;

        csrilu02Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrilu02Info(&info));

        const hipsparseSolvePolicy_t policy    = HIPSPARSE_SOLVE_POLICY_USE_LEVEL;
        const auto                   badPolicy = static_cast<hipsparseSolvePolicy_t>(-1);
        int                          bufSize   = 0;
        size_t                       bufSizeEx = 0;
        double                       tol       = 1e-5;
        T                            boost     = make_DataType<T>(1.0);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_numericBoost)(nullptr, info, 1, &tol, &boost),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_numericBoost)(handle, nullptr, 1, &tol, &boost),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_bufferSize)(nullptr,
                                                          4,
                                                          4,
                                                          descr,
                                                          d_val.data(),
                                                          d_row_ptr.data(),
                                                          d_col_ind.data(),
                                                          info,
                                                          &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_bufferSize)(handle,
                                                          -1,
                                                          4,
                                                          descr,
                                                          d_val.data(),
                                                          d_row_ptr.data(),
                                                          d_col_ind.data(),
                                                          info,
                                                          &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_bufferSize)(handle,
                                                          4,
                                                          4,
                                                          descr,
                                                          d_val.data(),
                                                          d_row_ptr.data(),
                                                          d_col_ind.data(),
                                                          info,
                                                          nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_bufferSizeExt)(nullptr,
                                                             4,
                                                             4,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             info,
                                                             &bufSizeEx),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_bufferSizeExt)(handle,
                                                             4,
                                                             4,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             info,
                                                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_analysis)(nullptr,
                                                        4,
                                                        4,
                                                        descr,
                                                        d_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        info,
                                                        policy,
                                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02_analysis)(handle,
                                                        4,
                                                        4,
                                                        descr,
                                                        d_val.data(),
                                                        d_row_ptr.data(),
                                                        d_col_ind.data(),
                                                        info,
                                                        badPolicy,
                                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02)(nullptr,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               policy,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrilu02)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               info,
                                               badPolicy,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        int position = 0;
        ASSERT_EQ(hipsparseXcsrilu02_zeroPivot(nullptr, info, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrilu02_zeroPivot(handle, nullptr, &position),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrilu02_zeroPivot(handle, info, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrilu02Info(info));
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(Csrilu02InvalidArgs, EachArgument)
    {
        using T                = TypeParam;
        T      one             = make_DataType<T>(1.0);
        double tol             = 1.0;
        int    result          = 0;
        int    buffer_size_int = 0;
        size_t buffer_size     = 0;

        csrilu02Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrilu02Info(&info));

        expect_each_argument_checked("hipsparseXcsrilu02_zeroPivot",
                                     hipsparseXcsrilu02_zeroPivot,
                                     {},
                                     this->handle,
                                     info,
                                     &result);
        expect_each_argument_checked("csrilu02_numericBoost",
                                     HIPSPARSE_TYPED(TypeParam, csrilu02_numericBoost),
                                     {/* enable_boost */ 2},
                                     this->handle,
                                     info,
                                     1,
                                     &tol,
                                     &one);
        expect_each_argument_checked("csrilu02_bufferSize",
                                     HIPSPARSE_TYPED(TypeParam, csrilu02_bufferSize),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     &buffer_size_int);
        expect_each_argument_checked("csrilu02_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, csrilu02_bufferSizeExt),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     &buffer_size);
        expect_each_argument_checked("csrilu02_analysis",
                                     HIPSPARSE_TYPED(TypeParam, csrilu02_analysis),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());
        expect_each_argument_checked("csrilu02",
                                     HIPSPARSE_TYPED(TypeParam, csrilu02),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->descr,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     info,
                                     HIPSPARSE_SOLVE_POLICY_USE_LEVEL,
                                     this->d_buf.data());

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrilu02Info(info));
    }

    REGISTER_TYPED_TEST_SUITE_P(Csrilu02InvalidArgs, EachArgument, Csrilu02);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csrilu02InvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
