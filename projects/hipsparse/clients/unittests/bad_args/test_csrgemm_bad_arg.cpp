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
#include <set>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::expect_each_argument_checked;
    using hipsparse_simple_test::make_values;
    using hipsparse_simple_test::null_if;

    template <typename T>
    class CsrgemmInvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(CsrgemmInvalidArgs);

    TYPED_TEST_P(CsrgemmInvalidArgs, Csrgemm)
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

        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                 badOp = static_cast<hipsparseOperation_t>(-1);
        const T                    alpha = make_DataType<T>(1.0);
        const T                    beta  = make_DataType<T>(1.0);
        int                        nnzC  = 0;

        ASSERT_EQ(hipsparseXcsrgemmNnz(nullptr,
                                       op,
                                       op,
                                       4,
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
        ASSERT_EQ(hipsparseXcsrgemmNnz(handle,
                                       badOp,
                                       op,
                                       4,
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
        ASSERT_EQ(hipsparseXcsrgemmNnz(handle,
                                       op,
                                       badOp,
                                       4,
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
        ASSERT_EQ(hipsparseXcsrgemmNnz(handle,
                                       op,
                                       op,
                                       -1,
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
        ASSERT_EQ(hipsparseXcsrgemmNnz(handle,
                                       op,
                                       op,
                                       4,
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

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm)(nullptr,
                                              op,
                                              op,
                                              4,
                                              4,
                                              4,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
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
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm)(handle,
                                              badOp,
                                              op,
                                              4,
                                              4,
                                              4,
                                              descr,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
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

        csrgemm2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrgemm2Info(&info));
        size_t bufSize = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm2_bufferSizeExt)(nullptr,
                                                             4,
                                                             4,
                                                             4,
                                                             &alpha,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             &beta,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             info,
                                                             &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm2_bufferSizeExt)(handle,
                                                             4,
                                                             4,
                                                             4,
                                                             &alpha,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             &beta,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             nullptr,
                                                             &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm2_bufferSizeExt)(handle,
                                                             4,
                                                             4,
                                                             4,
                                                             &alpha,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             &beta,
                                                             descr,
                                                             4,
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             info,
                                                             nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcsrgemm2Nnz(nullptr,
                                        4,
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
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        d_row_ptr_c.data(),
                                        &nnzC,
                                        info,
                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsrgemm2Nnz(handle,
                                        4,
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
                                        4,
                                        d_row_ptr.data(),
                                        d_col_ind.data(),
                                        descr,
                                        d_row_ptr_c.data(),
                                        nullptr,
                                        info,
                                        d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrgemm2)(nullptr,
                                               4,
                                               4,
                                               4,
                                               &alpha,
                                               descr,
                                               4,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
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
                                               info,
                                               d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrgemm2Info(info));
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(CsrgemmInvalidArgs, EachArgument)
    {
        int result = 0;

        expect_each_argument_checked("hipsparseXcsrgemmNnz",
                                     hipsparseXcsrgemmNnz,
                                     {},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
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
        expect_each_argument_checked("csrgemm",
                                     HIPSPARSE_TYPED(TypeParam, csrgemm),
                                     {},
                                     this->handle,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                     4,
                                     4,
                                     4,
                                     this->descr,
                                     4,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     2,
                                     this->d_val.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind.data(),
                                     this->descr,
                                     this->d_val_c.data(),
                                     this->d_row_ptr.data(),
                                     this->d_col_ind_c.data());
    }

    // C = alpha * A * B + beta * D. The product or D is left out by passing a null alpha or beta,
    // so the arguments that must be valid depend on which terms are present. The sizes of the
    // term that is left out are ignored.
    TYPED_TEST_P(CsrgemmInvalidArgs, EachArgumentCsrgemm2)
    {
        using T             = TypeParam;
        const T one         = make_DataType<T>(1.0);
        int     nnz         = 0;
        size_t  buffer_size = 0;

        csrgemm2Info_t info = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateCsrgemm2Info(&info));

        for(const bool product : {true, false})
        {
            SCOPED_TRACE(product ? "C = alpha * A * B" : "C = beta * D");

            // Arguments of the term that is present
            const int           k     = product ? 4 : 0;
            const T*            alpha = null_if(!product, &one);
            const T*            beta  = null_if(product, &one);
            hipsparseMatDescr_t descrAB
                = product ? static_cast<hipsparseMatDescr_t>(this->descr) : nullptr;
            hipsparseMatDescr_t descrD
                = product ? nullptr : static_cast<hipsparseMatDescr_t>(this->descr);
            const int  nnzAB = product ? 4 : 0;
            const int  nnzD  = product ? 0 : 4;
            const T*   valAB = null_if(!product, this->d_val.data());
            const int* ptrAB = null_if(!product, this->d_row_ptr.data());
            const int* indAB = null_if(!product, this->d_col_ind.data());
            const T*   valD  = null_if(product, this->d_val.data());
            const int* ptrD  = null_if(product, this->d_row_ptr.data());
            const int* indD  = null_if(product, this->d_col_ind.data());

            expect_each_argument_checked(
                "csrgemm2_bufferSizeExt",
                HIPSPARSE_TYPED(T, csrgemm2_bufferSizeExt),
                product ? std::set<int>{/* nnzD */ 15}
                        : std::set<int>{/* k */ 3, /* nnzA */ 6, /* nnzB */ 10},
                this->handle,
                4,
                4,
                k,
                alpha,
                descrAB,
                nnzAB,
                ptrAB,
                indAB,
                descrAB,
                nnzAB,
                ptrAB,
                indAB,
                beta,
                descrD,
                nnzD,
                ptrD,
                indD,
                info,
                &buffer_size);
            expect_each_argument_checked(
                "hipsparseXcsrgemm2Nnz",
                hipsparseXcsrgemm2Nnz,
                product ? std::set<int>{/* nnzD */ 13}
                        : std::set<int>{/* nnzA */ 5, /* nnzB */ 9, /* pBuffer */ 20},
                this->handle,
                4,
                4,
                k,
                descrAB,
                nnzAB,
                ptrAB,
                indAB,
                descrAB,
                nnzAB,
                ptrAB,
                indAB,
                descrD,
                nnzD,
                ptrD,
                indD,
                this->descr,
                this->d_row_ptr_c.data(),
                &nnz,
                info,
                this->d_buf.data());
            expect_each_argument_checked(
                "csrgemm2",
                HIPSPARSE_TYPED(T, csrgemm2),
                product ? std::set<int>{/* nnzD */ 17}
                        : std::set<int>{/* nnzA */ 6, /* nnzB */ 11, /* pBuffer */ 26},
                this->handle,
                4,
                4,
                k,
                alpha,
                descrAB,
                nnzAB,
                valAB,
                ptrAB,
                indAB,
                descrAB,
                nnzAB,
                valAB,
                ptrAB,
                indAB,
                beta,
                descrD,
                nnzD,
                valD,
                ptrD,
                indD,
                this->descr,
                this->d_val_c.data(),
                this->d_row_ptr_c.data(),
                this->d_col_ind_c.data(),
                info,
                this->d_buf.data());
        }

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyCsrgemm2Info(info));
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrgemmInvalidArgs, EachArgumentCsrgemm2, EachArgument, Csrgemm);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrgemmInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
