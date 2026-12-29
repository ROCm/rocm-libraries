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

#include "utility.hpp"

#include <gtest/gtest.h>
#include <vector>

namespace
{
    class ilu0_numeric_boost : public ::testing::TestWithParam<hipsparseIndexBase_t>
    {
    protected:
        const hipsparseIndexBase_t base = GetParam();
        const std::vector<int>     ptr{base, base + 1};
        const std::vector<int>     col{base};

        template <typename T>
        void check_pivot(T pivot, T boost, T expected)
        {
            const int      rows = static_cast<int>(ptr.size()) - 1;
            const double   tol  = 2.0;
            std::vector<T> csr(col.size(), pivot);
            std::vector<T> bsr = csr;
            ASSERT_EQ(
                host_csrilu0(rows, ptr.data(), col.data(), csr.data(), base, true, tol, boost), -1);
            EXPECT_EQ(csr[0], expected);

            int structural, numerical;
            host_bsrilu02(HIPSPARSE_DIRECTION_ROW,
                          rows,
                          1,
                          ptr,
                          col,
                          bsr,
                          base,
                          &structural,
                          &numerical,
                          true,
                          tol,
                          boost);
            EXPECT_EQ(structural, -1);
            EXPECT_EQ(numerical, -1);
            EXPECT_EQ(bsr[0], expected);
        }
    };

    TEST_P(ilu0_numeric_boost, csrilu02_bsrilu02_sign)
    {
        check_pivot(1.0f, -3.0f, 3.0f);
        check_pivot(-2.0, 3.0, -3.0);
        check_pivot(0.0, -3.0, 3.0);
        check_pivot(4.0, -3.0, 4.0);
    }

    TEST_P(ilu0_numeric_boost, csrilu02_bsrilu02_phase)
    {
        check_pivot(make_hipComplex(0, -1), make_hipComplex(-3, 4), make_hipComplex(0, -5));
        check_pivot(
            make_hipDoubleComplex(0, 0), make_hipDoubleComplex(-3, 4), make_hipDoubleComplex(5, 0));
    }

    TEST_P(ilu0_numeric_boost, csrilu02_zero_boost_dependency)
    {
        // Boosting the first diagonal to zero stops factorization before the dependent rows.
        const int row_ptr[] = {base, base + 1, base + 3, base + 6};
        const int col_ind[] = {base, base, base + 1, base, base + 1, base + 2};
        float     val[]     = {1, 1, 2, 1, 4, 1};

        ASSERT_EQ(host_csrilu0(3, row_ptr, col_ind, val, base, true, 1.0, 0.0f), base);
        EXPECT_EQ(val[0], 0);
        EXPECT_EQ(val[1], 1);
        EXPECT_EQ(val[2], 2);
        EXPECT_EQ(val[3], 1);
        EXPECT_EQ(val[4], 4);
        EXPECT_EQ(val[5], 1);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin,
                             ilu0_numeric_boost,
                             ::testing::Values(HIPSPARSE_INDEX_BASE_ZERO,
                                               HIPSPARSE_INDEX_BASE_ONE));
}
