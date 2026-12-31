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

#include "hipsparse.hpp"
#include "simple_test_helpers.hpp"

#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::make_values;

    template <typename T>
    class CsrcolorInvalidArgs : public ::testing::Test
    {
    protected:
        hipsparseLocalHandle_t               handle;
        hipsparse_simple_test::LocalMatDescr descr;
        hipsparseColorInfo_t                 info = nullptr;
        DeviceBuffer<int>                    d_row_ptr;
        DeviceBuffer<int>                    d_col_ind;
        DeviceBuffer<T>                      d_val;
        DeviceBuffer<int>                    d_coloring;
        DeviceBuffer<int>                    d_reordering;

        void SetUp() override
        {
            ASSERT_HIPSPARSE_SUCCESS(hipsparseCreateColorInfo(&info));
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host(make_values<T>({1.0, 1.0, 1.0, 1.0})));
            ASSERT_HIP_SUCCESS(d_coloring.allocate(4));
            ASSERT_HIP_SUCCESS(d_reordering.allocate(4));
        }

        void TearDown() override
        {
            if(info != nullptr)
            {
                hipsparseDestroyColorInfo(info);
            }
        }
    };

    TYPED_TEST_SUITE_P(CsrcolorInvalidArgs);

    TYPED_TEST_P(CsrcolorInvalidArgs, Csrcolor)
    {
        using T            = TypeParam;
        auto& handle       = this->handle;
        auto& descr        = this->descr;
        auto& info         = this->info;
        auto& d_row_ptr    = this->d_row_ptr;
        auto& d_col_ind    = this->d_col_ind;
        auto& d_val        = this->d_val;
        auto& d_coloring   = this->d_coloring;
        auto& d_reordering = this->d_reordering;

        const hipsparse::floating_data_t<T> frac    = 1.0f;
        int                                 ncolors = 0;

        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(nullptr,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               -1,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               -1,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               nullptr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               nullptr,
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               nullptr,
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               nullptr,
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               nullptr,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               nullptr,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               nullptr,
                                               d_reordering.data(),
                                               info),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(HIPSPARSE_TYPED(T, csrcolor)(handle,
                                               4,
                                               4,
                                               descr,
                                               d_val.data(),
                                               d_row_ptr.data(),
                                               d_col_ind.data(),
                                               &frac,
                                               &ncolors,
                                               d_coloring.data(),
                                               d_reordering.data(),
                                               nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }
    REGISTER_TYPED_TEST_SUITE_P(CsrcolorInvalidArgs, Csrcolor);
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrcolorInvalidArgs,
                                   hipsparse_simple_test::AllTypes,
                                   hipsparse_simple_test::TypeName);
} // namespace
