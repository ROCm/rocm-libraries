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
    class Gtsv2InvalidArgs : public ::testing::Test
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

    TYPED_TEST_SUITE_P(Gtsv2InvalidArgs);

    TYPED_TEST_P(Gtsv2InvalidArgs, Gtsv2)
    {
        using T      = TypeParam;
        auto& handle = this->handle;
        auto& d_dl   = this->d_dl;
        auto& d_d    = this->d_d;
        auto& d_du   = this->d_du;
        auto& d_B    = this->d_B;
        auto& d_buf  = this->d_buf;

        size_t bufSize = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2_bufferSizeExt)(
                      nullptr, 4, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2_bufferSizeExt)(
                      handle, -1, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2_bufferSizeExt)(
                      handle, 4, -1, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2_bufferSizeExt)(
                      handle, 4, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 0, &bufSize),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2_bufferSizeExt)(
                      handle, 4, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(
            HIPSPARSE_TYPED(T, gtsv2)(
                nullptr, 4, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, d_buf.data()),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2)(
                      handle, 4, 2, nullptr, d_d.data(), d_du.data(), d_B.data(), 4, d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2)(
                      handle, 4, 2, d_dl.data(), nullptr, d_du.data(), d_B.data(), 4, d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2)(
                      handle, 4, 2, d_dl.data(), d_d.data(), nullptr, d_B.data(), 4, d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2)(
                      handle, 4, 2, d_dl.data(), d_d.data(), d_du.data(), nullptr, 4, d_buf.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, gtsv2)(
                      handle, 4, 2, d_dl.data(), d_d.data(), d_du.data(), d_B.data(), 4, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    // Every pointer, size and enum argument of every routine, one invalid at a time.
    TYPED_TEST_P(Gtsv2InvalidArgs, EachArgument)
    {
        size_t buffer_size = 0;

        expect_each_argument_checked("gtsv2_bufferSizeExt",
                                     HIPSPARSE_TYPED(TypeParam, gtsv2_bufferSizeExt),
                                     {/* dl */ 3, /* d */ 4, /* du */ 5, /* B */ 6},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dl.data(),
                                     this->d_d.data(),
                                     this->d_du.data(),
                                     this->d_B.data(),
                                     4,
                                     &buffer_size);
        expect_each_argument_checked("gtsv2",
                                     HIPSPARSE_TYPED(TypeParam, gtsv2),
                                     {},
                                     this->handle,
                                     4,
                                     4,
                                     this->d_dl.data(),
                                     this->d_d.data(),
                                     this->d_du.data(),
                                     this->d_B.data(),
                                     4,
                                     this->d_buf.data());
    }

    REGISTER_TYPED_TEST_SUITE_P(Gtsv2InvalidArgs, EachArgument, Gtsv2);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Gtsv2InvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
