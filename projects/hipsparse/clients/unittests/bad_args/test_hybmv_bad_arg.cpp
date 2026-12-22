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
    using hipsparse_simple_test::make_values;

    template <typename T>
    class HybmvInvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(HybmvInvalidArgs);

    TYPED_TEST_P(HybmvInvalidArgs, Hybmv)
    {
        using T         = TypeParam;
        auto& handle    = this->handle;
        auto& descr     = this->descr;
        auto& d_row_ptr = this->d_row_ptr;
        auto& d_col_ind = this->d_col_ind;
        auto& d_val     = this->d_val;
        auto& d_x       = this->d_x;
        auto& d_y       = this->d_y;

        hipsparseHybMat_t hyb = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateHybMat(&hyb));
        ASSERT_HIPSPARSE_SUCCESS(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                                             4,
                                                             4,
                                                             descr,
                                                             d_val.data(),
                                                             d_row_ptr.data(),
                                                             d_col_ind.data(),
                                                             hyb,
                                                             0,
                                                             HIPSPARSE_HYB_PARTITION_AUTO));

        const T                    alpha = make_DataType<T>(1.0);
        const T                    beta  = make_DataType<T>(0.0);
        const hipsparseOperation_t op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto                 badOp = static_cast<hipsparseOperation_t>(-1);

        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      nullptr, op, &alpha, descr, hyb, d_x.data(), &beta, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      handle, badOp, &alpha, descr, hyb, d_x.data(), &beta, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      handle, op, nullptr, descr, hyb, d_x.data(), &beta, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      handle, op, &alpha, nullptr, hyb, d_x.data(), &beta, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      handle, op, &alpha, descr, nullptr, d_x.data(), &beta, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, hybmv)(handle, op, &alpha, descr, hyb, nullptr, &beta, d_y.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hybmv)(
                      handle, op, &alpha, descr, hyb, d_x.data(), nullptr, d_y.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            HIPSPARSE_TYPED(T, hybmv)(handle, op, &alpha, descr, hyb, d_x.data(), &beta, nullptr),
            HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyHybMat(hyb));
    }
    REGISTER_TYPED_TEST_SUITE_P(HybmvInvalidArgs, Hybmv);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   HybmvInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
