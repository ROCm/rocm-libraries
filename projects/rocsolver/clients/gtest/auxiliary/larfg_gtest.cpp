/* **************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#include "common/auxiliary/testing_larfg.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
using namespace std;

template <typename T>
void check_larfg_scale()
{
    using S = decltype(std::real(T{}));
    constexpr int exponent = sizeof(S) == sizeof(float) ? 100 : 900;
    const S tol = 10 * std::numeric_limits<S>::epsilon();
    rocblas_local_handle handle;
    auto check = [&](T alpha, T tail, S scale, int n = 2, int inc = 1) {
        SCOPED_TRACE(scale);
        SCOPED_TRACE(n);
        const int size = 2 + (n - 1) * inc;
        host_strided_batch_vector<T> h(size, 1, size, 1);
        device_strided_batch_vector<T> d(size, 1, size, 1);
        CHECK_HIP_ERROR(d.memcheck());
        std::vector<T> x(size - 2, T(0));
        x[(n - 2) * inc] = tail;
        if(n > 2)
            x[0] = -tail;

        h[0][0] = alpha;
        h[0][1] = 0;
        std::copy(x.begin(), x.end(), h[0] + 2);
        CHECK_HIP_ERROR(d.transfer_from(h));
        CHECK_ROCBLAS_ERROR(rocsolver_larfg(handle, n, d.data(), d.data() + 2, inc, d.data() + 1));
        CHECK_HIP_ERROR(h.transfer_from(d));

        // Check H^H [alpha; tail] = [beta; 0] independently of LAPACK.
        // Normalize the inputs first so the check itself is safe at both extremes.
        if(n == 2)
        {
            auto as_complex = [](T z) { return std::complex<S>(std::real(z), std::imag(z)); };
            const auto a = as_complex(alpha) / scale;
            const auto b = as_complex(tail) / scale;
            const auto v = as_complex(h[0][2]);
            const auto dot = std::conj(as_complex(h[0][1])) * (a + std::conj(v) * b);
            EXPECT_LE(std::abs(a - dot - as_complex(h[0][0]) / scale), tol);
            EXPECT_LE(std::abs(b - v * dot), tol);
        }

        T tau;
        cpu_larfg(n, &alpha, x.data(), inc, &tau);
#ifdef ROCSOLVER_ENABLE_LARFG_TAU2
        if(tau == T(0))
        {
            tau = 2;
            alpha = -alpha;
        }
#endif
        // Check relative errors even when beta or a normalized entry is tiny.
        EXPECT_LE(std::abs((h[0][0] - alpha) / scale), tol);
        EXPECT_LE(std::abs(h[0][1] - tau), tol);
        for(int i = 0; i < size - 2; ++i)
            EXPECT_LE(std::abs(h[0][i + 2] - x[i]), tol * std::abs(x[i]));
    };

    // The twelve n=2 cases from #15630, plus strided multi-wave reductions.
    for(S scale : {std::ldexp(S(1), -exponent), S(1), std::ldexp(S(1), exponent)})
    {
        T alpha = 2 * scale;
        if constexpr(rocblas_is_complex<T>)
            alpha = T(2 * scale, 2 * scale);
        check(alpha, scale, scale);
        check(-alpha, scale, scale, 258, 2);
    }

    // Nonzero subnormal square as seen in FP64 GESVD.
    const S tiny = sizeof(S) == sizeof(float) ? 1e-21 : 1e-161;
    check(0, tiny, tiny);
    const S subnormal = std::numeric_limits<S>::min() / 2;
    check(0, subnormal, subnormal);

    // Scaling down can erase a tail whose original square was exact.
    const S large = std::ldexp(S(1), std::numeric_limits<S>::max_exponent / 2 - 1);
    check(large, 1, large);
    check(large, 0, large);

    // The real part's square is normal but the tail's square rounds to zero.
    const S small = 2 / large;
    const S tail = sizeof(S) == sizeof(float) ? 0x1p-76 : 0x1p-540;
    check(small, tail, small);
    if constexpr(rocblas_is_complex<T>)
    {
        check(T(small, tail), 0, small);
        check(T(large, 0), T(0, 1), large);
        check(T(0, subnormal), 0, subnormal);
    }
}

TEST(checkin_lapack, larfg_extreme_scales)
{
    check_larfg_scale<float>();
    check_larfg_scale<double>();
    check_larfg_scale<rocblas_float_complex>();
    check_larfg_scale<rocblas_double_complex>();
}

template <typename I>
using larfg_tuple = std::tuple<I, I, int>;

// case when n = 0, incx = 0, singular = 0 also execute the bad arguments test
// (null handle, null pointers and invalid values)

const vector<int> singular_range = {
    0, // alpha random, x random,
    1, // alpha random and real, x = 0
};

const vector<int> incx_range = {
    // invalid
    -1,
    0,
    // normal (valid) samples
    1,
    5,
    8,
    10,
};

const vector<int64_t> incx_range_64 = {
    // invalid
    -1,
    0,
    // normal (valid) samples
    1,
    5,
    8,
    10,
};

// for weekly_lapack tests
template <typename I>
const static vector<I> very_large_incx_range = {
    1,
};

// for checkin_lapack tests
const vector<int> n_size_range = {
    // quick return
    0,
    // invalid
    -1,
    // normal (valid) samples
    1,
    12,
    20,
    35,
};

const vector<int64_t> n_size_range_64 = {
    // quick return
    0,
    // invalid
    -1,
    // normal (valid) samples
    1,
    12,
    20,
    35,
};

// for daily_lapack tests
const vector<int> large_n_size_range = {
    192,
    640,
    1024,
    2547,
};

const vector<int64_t> large_n_size_range_64 = {
    192,
    640,
    1024,
    2547,
};

// for weekly_lapack tests
template <typename I>
const static vector<I> very_large_n_size_range = {
    98305, // test BLAS implementation (n > kernel launch bounds for all arch.)
};

template <typename I>
Arguments larfg_setup_arguments(larfg_tuple<I> tup)
{
    I n_size = std::get<0>(tup);
    I inc = std::get<1>(tup);
    int singular = std::get<2>(tup);

    Arguments arg;

    arg.set<I>("n", n_size);
    arg.set<I>("incx", inc);
    arg.set<int>("singular", singular);

    arg.timing = 0;

    return arg;
}

template <typename I>
class LARFG_BASE : public ::TestWithParam<larfg_tuple<I>>
{
protected:
    void TearDown() override
    {
        ASSERT_EQ(hipGetLastError(), hipSuccess);
    }

    template <typename T>
    void run_tests()
    {
        Arguments arg = larfg_setup_arguments(this->GetParam());

        if(arg.peek<I>("n") == 0 && arg.peek<I>("incx") == 0 && arg.peek<int>("singular") == 0)
            testing_larfg_bad_arg<T, I>();

        testing_larfg<T, I>(arg);
    }
};

class LARFG : public LARFG_BASE<rocblas_int>
{
};
class LARFG_64 : public LARFG_BASE<int64_t>
{
};

// non-batch tests

TEST_P(LARFG, __float)
{
    run_tests<float>();
}

TEST_P(LARFG, __double)
{
    run_tests<double>();
}

TEST_P(LARFG, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(LARFG, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

TEST_P(LARFG_64, __float)
{
    run_tests<float>();
}

TEST_P(LARFG_64, __double)
{
    run_tests<double>();
}

TEST_P(LARFG_64, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(LARFG_64, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         LARFG,
                         Combine(ValuesIn(large_n_size_range),
                                 ValuesIn(incx_range),
                                 ValuesIn(singular_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         LARFG,
                         Combine(ValuesIn(n_size_range),
                                 ValuesIn(incx_range),
                                 ValuesIn(singular_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         LARFG_64,
                         Combine(ValuesIn(large_n_size_range_64),
                                 ValuesIn(incx_range_64),
                                 ValuesIn(singular_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         LARFG_64,
                         Combine(ValuesIn(n_size_range_64),
                                 ValuesIn(incx_range_64),
                                 ValuesIn(singular_range)));

INSTANTIATE_TEST_SUITE_P(weekly_lapack,
                         LARFG,
                         Combine(ValuesIn((very_large_n_size_range<int>)),
                                 ValuesIn((very_large_incx_range<int>)),
                                 ValuesIn(singular_range)));

INSTANTIATE_TEST_SUITE_P(weekly_lapack,
                         LARFG_64,
                         Combine(ValuesIn((very_large_n_size_range<int64_t>)),
                                 ValuesIn((very_large_incx_range<int64_t>)),
                                 ValuesIn(singular_range)));
