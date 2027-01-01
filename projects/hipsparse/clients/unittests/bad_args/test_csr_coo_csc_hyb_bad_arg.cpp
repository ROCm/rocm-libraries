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
    using hipsparse_simple_test::LocalMatDescr;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class CsrCooCscHybInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t handle;
        LocalMatDescr          descr;
        DeviceBuffer<int>      d_row_ptr;
        DeviceBuffer<int>      d_col_ind;
        DeviceBuffer<int>      d_out_ptr;
        DeviceBuffer<int>      d_out_ind;
        DeviceBuffer<T>        d_val;
        DeviceBuffer<T>        d_out_val;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_out_ptr.allocate(5));
            ASSERT_HIP_SUCCESS(d_out_ind.allocate(4));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_out_val.allocate(16));
        }
    };

    TYPED_TEST_SUITE_P(CsrCooCscHybInvalidArgs);

    TYPED_TEST_P(CsrCooCscHybInvalidArgs, CsrCooCscHyb)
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

        const hipsparseIndexBase_t base    = HIPSPARSE_INDEX_BASE_ZERO;
        const auto                 badBase = static_cast<hipsparseIndexBase_t>(-1);
        const hipsparseAction_t    act     = HIPSPARSE_ACTION_NUMERIC;
        const auto                 badAct  = static_cast<hipsparseAction_t>(-1);
        const auto                 badPart = static_cast<hipsparseHybPartition_t>(-1);

        ASSERT_EQ(hipsparseXcsr2coo(nullptr, d_row_ptr.data(), 4, 4, d_out_ind.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2coo(handle, nullptr, 4, 4, d_out_ind.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2coo(handle, d_row_ptr.data(), -1, 4, d_out_ind.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2coo(handle, d_row_ptr.data(), 4, -1, d_out_ind.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2coo(handle, d_row_ptr.data(), 4, 4, nullptr, base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcsr2coo(handle, d_row_ptr.data(), 4, 4, d_out_ind.data(), badBase),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseXcoo2csr(nullptr, d_col_ind.data(), 4, 4, d_out_ptr.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoo2csr(handle, nullptr, 4, 4, d_out_ptr.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoo2csr(handle, d_col_ind.data(), -1, 4, d_out_ptr.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoo2csr(handle, d_col_ind.data(), 4, -1, d_out_ptr.data(), base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoo2csr(handle, d_col_ind.data(), 4, 4, nullptr, base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseXcoo2csr(handle, d_col_ind.data(), 4, 4, d_out_ptr.data(), badBase),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(nullptr,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              -1,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              -1,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              -1,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              nullptr,
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              nullptr,
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              nullptr,
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              nullptr,
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              nullptr,
                                              d_out_ptr.data(),
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              nullptr,
                                              act,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              badAct,
                                              base),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2csc)(handle,
                                              4,
                                              4,
                                              4,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              d_out_val.data(),
                                              d_out_ind.data(),
                                              d_out_ptr.data(),
                                              act,
                                              badBase),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        hipsparseHybMat_t hyb = nullptr;
        ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateHybMat(&hyb));
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(nullptr,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              -1,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              -1,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              nullptr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              descr,
                                              nullptr,
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              nullptr,
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              nullptr,
                                              hyb,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              nullptr,
                                              0,
                                              HIPSPARSE_HYB_PARTITION_AUTO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csr2hyb)(handle,
                                              4,
                                              4,
                                              descr,
                                              d_val.data(),
                                              d_row_ptr.data(),
                                              d_col_ind.data(),
                                              hyb,
                                              0,
                                              badPart),
                  HIPSPARSE_STATUS_INVALID_VALUE);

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
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      nullptr, descr, hyb, d_out_val.data(), d_out_ptr.data(), d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      handle, nullptr, hyb, d_out_val.data(), d_out_ptr.data(), d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      handle, descr, nullptr, d_out_val.data(), d_out_ptr.data(), d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      handle, descr, hyb, nullptr, d_out_ptr.data(), d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      handle, descr, hyb, d_out_val.data(), nullptr, d_out_ind.data()),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, hyb2csr)(
                      handle, descr, hyb, d_out_val.data(), d_out_ptr.data(), nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_HIPSPARSE_SUCCESS(hipsparseDestroyHybMat(hyb));
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrCooCscHybInvalidArgs, CsrCooCscHyb);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrCooCscHybInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
