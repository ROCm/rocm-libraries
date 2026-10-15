/* **************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights
 * reserved.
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

#include "common/auxiliary/testing_gecon.hpp"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
using namespace std;

template <typename I>
using gecon_tuple = std::tuple<vector<I>, char>;

// each size_range vector is a {N, lda}, or {N, lda, 1} with an exactly singular factor U (rcond
// must be zero), or {N, lda, 2} with a product of the estimate and anorm that overflows (rcond is
// subnormal; this requires a device that does not flush subnormals to zero), or {N, lda, 3} with
// unscaled solves that overflow (rcond must be zero)
// case when N == 0 also executes the bad arguments test

const vector<char> norm_range = {'1', 'I'};

// for checkin_lapack tests
const vector<vector<int>> matrix_size_range = {
    // quick return
    {0, 1},
    // invalid sizes
    {-1, 1},
    {10, 5},
    // normal (valid) samples
    {12, 12},
    {20, 25},
    {33, 50},
    // several waves (the LACN2 iteration is shared by the threads of a block)
    {65, 65},
    {100, 120},
    // exactly singular U
    {1, 1, 1},
    {20, 25, 1},
    // product of the estimate and anorm that overflows
    {1, 1, 2},
    {20, 20, 2},
    // unscaled solves that overflow
    {3, 3, 3},
    {20, 20, 3}};

const vector<vector<int64_t>> matrix_size_range_64 = {
    // quick return
    {0, 1},
    // invalid sizes
    {-1, 1},
    {10, 5},
    // normal (valid) samples
    {12, 12},
    {20, 25},
    {33, 50},
    // several waves (the LACN2 iteration is shared by the threads of a block)
    {65, 65},
    {100, 120},
    // exactly singular U
    {1, 1, 1},
    {20, 25, 1},
    // product of the estimate and anorm that overflows
    {1, 1, 2},
    {20, 20, 2},
    // unscaled solves that overflow
    {3, 3, 3},
    {20, 20, 3}};

// for daily_lapack tests
const vector<vector<int>> large_matrix_size_range = {
    {192, 192}, {257, 260}, {640, 800}, {1024, 1200}, {2048, 2050}, {300, 300, 1}, {2100, 2100, 1}};

const vector<vector<int64_t>> large_matrix_size_range_64 = {
    {192, 192}, {257, 260}, {640, 800}, {1024, 1200}, {2547, 2550}, {300, 300, 1}, {2100, 2100, 1}};

template <typename I>
Arguments gecon_setup_arguments(gecon_tuple<I> tup)
{
    vector<I> matrix_size = std::get<0>(tup);
    char norm_type = std::get<1>(tup);

    Arguments arg;

    arg.set<I>("n", matrix_size[0]);
    arg.set<I>("lda", matrix_size[1]);
    arg.set<char>("norm_type", norm_type);

    // singular U, or overflows (see gecon_initData)
    if(matrix_size.size() > 2)
        arg.set<rocblas_int>("singular", matrix_size[2]);

    arg.timing = 0;

    return arg;
}

template <typename I>
class GECON_BASE : public ::TestWithParam<gecon_tuple<I>>
{
protected:
    void TearDown() override
    {
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }

    template <typename T>
    void run_tests()
    {
        Arguments arg = gecon_setup_arguments(this->GetParam());

        if(arg.peek<I>("n") == 0 && arg.peek<char>("norm_type") == '1')
            testing_gecon_bad_arg<T, I>();

        testing_gecon<T, I>(arg);
    }
};

class GECON : public GECON_BASE<rocblas_int>
{
};

class GECON_64 : public GECON_BASE<int64_t>
{
};

TEST_P(GECON, __float)
{
    run_tests<float>();
}

TEST_P(GECON, __double)
{
    run_tests<double>();
}

TEST_P(GECON, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(GECON, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

TEST_P(GECON_64, __float)
{
    run_tests<float>();
}

TEST_P(GECON_64, __double)
{
    run_tests<double>();
}

TEST_P(GECON_64, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(GECON_64, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         GECON,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(norm_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         GECON,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(norm_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         GECON_64,
                         Combine(ValuesIn(large_matrix_size_range_64), ValuesIn(norm_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         GECON_64,
                         Combine(ValuesIn(matrix_size_range_64), ValuesIn(norm_range)));
