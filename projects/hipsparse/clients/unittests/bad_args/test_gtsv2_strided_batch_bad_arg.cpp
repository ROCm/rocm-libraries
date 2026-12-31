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
    class Gtsv2StridedBatchInvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(Gtsv2StridedBatchInvalidArgs);

    TYPED_TEST_P(Gtsv2StridedBatchInvalidArgs, Gtsv2StridedBatch)
    {
        using T      = TypeParam;
        auto& handle = this->handle;
        auto& d_dl   = this->d_dl;
        auto& d_d    = this->d_d;
        auto& d_du   = this->d_du;
        auto& d_B    = this->d_B;
        auto& d_buf  = this->d_buf;

        size_t bufSize = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch_bufferSizeExt)(
                      nullptr, 4, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 2, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch_bufferSizeExt)(
                      handle, -1, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 2, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch_bufferSizeExt)(
                      handle, 4, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), -1, 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch_bufferSizeExt)(
                      handle, 4, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 2, 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gtsv2StridedBatch)(
                nullptr, 4, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 2, 4, d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch)(
                      handle, 4, nullptr, d_d.data(), d_du.data(), d_B.data(), 2, 4, d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Known rocSPARSE bug: rocsparse_sgtsv_no_pivot_strided_batch accepts nullptr pBuffer and returns SUCCESS.
    TYPED_TEST_P(Gtsv2StridedBatchInvalidArgs, Gtsv2StridedBatchNullBuffer_known_bug)
    {
        using T      = TypeParam;
        auto& handle = this->handle;
        auto& d_dl   = this->d_dl;
        auto& d_d    = this->d_d;
        auto& d_du   = this->d_du;
        auto& d_B    = this->d_B;

        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2StridedBatch)(
                      handle, 4, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 2, 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(Gtsv2StridedBatchInvalidArgs, EachArgument)
    {
        size_t buffer_size = 0;

        expect_each_argument_checked("gtsv2StridedBatch_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, gtsv2StridedBatch_bufferSizeExt),
                                     {/* dl */ 2, /* d */ 3, /* du */ 4, /* x */ 5},
                                     this->handle,
                                     4,
                                     this->d_dl.data(),
                                     this->d_d.data(),
                                     this->d_du.data(),
                                     this->d_val.data(),
                                     4,
                                     4,
                                     &buffer_size);
        expect_each_argument_checked("gtsv2StridedBatch",
                                     HIPSPARSE_TYPED(TypeParam, gtsv2StridedBatch),
                                     {/* pBuffer */ 8},
                                     this->handle,
                                     4,
                                     this->d_dl.data(),
                                     this->d_d.data(),
                                     this->d_du.data(),
                                     this->d_val.data(),
                                     4,
                                     4,
                                     this->d_buf.data());
    }

    REGISTER_TYPED_TEST_SUITE_P(Gtsv2StridedBatchInvalidArgs,
                                EachArgument,
                                Gtsv2StridedBatch,
                                Gtsv2StridedBatchNullBuffer_known_bug);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Gtsv2StridedBatchInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
