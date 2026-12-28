/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#include "client_utility.hpp"
#include "rocblas_test.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace
{
    // Well conditioned triangular matrix with a diagonal between 1 and 2, a right-hand side of
    // ordinary size, and the solution by substitution on the host.
    template <typename T>
    void make_problem(int n, bool lower, std::vector<T>& a, std::vector<T>& b, std::vector<T>& x)
    {
        std::mt19937                           random(1);
        std::uniform_real_distribution<double> uniform(-1, 1);
        a.assign(size_t(n) * n, T(0));
        b.assign(n, T(0));
        for(int c = 0; c < n; c++)
            for(int r = 0; r < n; r++)
                if(r == c)
                    a[r + size_t(c) * n] = T(1.5 + uniform(random) / 2);
                else if((lower && r > c) || (!lower && r < c))
                    a[r + size_t(c) * n] = T(uniform(random) / std::sqrt(n));
        for(auto& v : b)
            v = T(uniform(random));

        x.assign(b.begin(), b.end());
        for(int i = 0; i < n; i++)
        {
            const int c = lower ? i : n - 1 - i;
            x[c] /= a[c + size_t(c) * n];
            for(int r = lower ? c + 1 : 0; r < (lower ? n : c); r++)
                x[r] -= a[r + size_t(c) * n] * x[c];
        }
    }

    enum class trsv_op_kind
    {
        trsv,
        trsm_one_column,
    };

    // Solves (scale * A) * x = scale * b; x must not depend on scale, a power of two.
    // Returns the largest relative error, or infinity if the result is not finite.
    template <typename T>
    double solve_scaled(rocblas_handle              handle,
                        bool                        lower,
                        int                         n,
                        trsv_op_kind                kind,
                        const std::vector<T>&       a,
                        const std::vector<T>&       b,
                        const std::vector<T>&       x,
                        double                      exponent)
    {
        const T scale = T(std::ldexp(1.0, int(exponent)));
        std::vector<T> as(a);
        std::vector<T> xs(b);
        for(auto& v : as)
            v *= scale;
        for(auto& v : xs)
            v *= scale;

        T* da = nullptr;
        T* dx = nullptr;
        EXPECT_EQ(hipSuccess, hipMalloc(&da, as.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&dx, xs.size() * sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMemcpy(da, as.data(), as.size() * sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemcpy(dx, xs.data(), xs.size() * sizeof(T), hipMemcpyHostToDevice));

        const rocblas_fill fill = lower ? rocblas_fill_lower : rocblas_fill_upper;
        rocblas_status     status;
        if(kind == trsv_op_kind::trsv)
        {
            if constexpr(std::is_same_v<T, float>)
                status = rocblas_strsv(handle, fill, rocblas_operation_none,
                                       rocblas_diagonal_non_unit, n, da, n, dx, 1);
            else
                status = rocblas_dtrsv(handle, fill, rocblas_operation_none,
                                       rocblas_diagonal_non_unit, n, da, n, dx, 1);
        }
        else
        {
            const T one = 1;
            if constexpr(std::is_same_v<T, float>)
                status = rocblas_strsm(handle, rocblas_side_left, fill, rocblas_operation_none,
                                       rocblas_diagonal_non_unit, n, 1, &one, da, n, dx, n);
            else
                status = rocblas_dtrsm(handle, rocblas_side_left, fill, rocblas_operation_none,
                                       rocblas_diagonal_non_unit, n, 1, &one, da, n, dx, n);
        }
        EXPECT_EQ(rocblas_status_success, status);

        std::vector<T> got(n);
        EXPECT_EQ(hipSuccess, hipMemcpy(got.data(), dx, n * sizeof(T), hipMemcpyDeviceToHost));
        EXPECT_EQ(hipSuccess, hipFree(da));
        EXPECT_EQ(hipSuccess, hipFree(dx));

        double largest = 0;
        for(auto v : x)
            largest = std::max(largest, std::abs(double(v)));
        double error = 0;
        for(int i = 0; i < n; i++)
        {
            const double d = std::fabs(double(got[i]) - double(x[i])) / largest;
            error          = d <= error ? error : std::isfinite(d) ? d : std::numeric_limits<double>::infinity();
        }
        return error;
    }

    template <typename T>
    void check_scaled_trsv()
    {
        rocblas_local_handle handle;
        std::vector<double> exponents = std::is_same_v<T, float>
                                            ? std::vector<double>{0, -60, -70, -90, 60, 70, 90}
                                            : std::vector<double>{0, -500, -540, -900, 500, 540, 900};
        const double tolerance = std::is_same_v<T, float> ? 1e-3 : 1e-12;

        for(bool lower : {true, false})
            for(int n : {320, 321, 383, 384, 1000})
            {
                std::vector<T> a, b, x;
                make_problem<T>(n, lower, a, b, x);
                for(auto kind : {trsv_op_kind::trsv, trsv_op_kind::trsm_one_column})
                    for(double e : exponents)
                    {
                        double err = solve_scaled<T>(handle, lower, n, kind, a, b, x, e);
                        EXPECT_LE(err, tolerance)
                            << (lower ? "lower" : "upper") << " n=" << n
                            << (kind == trsv_op_kind::trsv ? " trsv" : " trsm 1 col")
                            << " s=2^" << int(e) << " rel error=" << err;
                    }
            }
    }

    // TEST_P, not TEST: googletest registers plain TEST suites before any TEST_P suite, so they
    // would run ahead of the multiheaded test, which must be the first to initialize rocBLAS.
    // TEST_P suites run in link order, after multiheaded_gtest.cpp.
    struct quick_trsv_scaled : testing::TestWithParam<int>
    {
    };

    // rocBLAS inverted 2x2 diagonal blocks with A[1] * (A[0] * A[LDA+1]); the product of the two
    // inverses overflowed or underflowed for matrices whose elements are far from 1, from n = 321
    // for the upper triangle and n = 384 for the lower (blocks of 64 rows).
    TEST_P(quick_trsv_scaled, scaled_diagonal_blocks)
    {
        check_scaled_trsv<float>();
        check_scaled_trsv<double>();
    }

    INSTANTIATE_STANDALONE_TEST_SUITE(quick_trsv_scaled);

} // namespace
