/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "common/auxiliary/testing_lacpy.hpp"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
using namespace std;

template <typename I>
using lacpy_tuple = std::tuple<vector<I>, printable_char>;

// each size_range vector is a {m, n, lda, ldb}

// each uplo_range is a {uplo}
// U = upper part, L = lower part, F = full matrix

// case when m == 0 and uplo = U also executes the bad arguments test

const vector<printable_char> uplo_range = {'U', 'L', 'F'};

// for checkin_lapack tests
const vector<vector<int>> matrix_size_range = {
    // quick return
    {0, 5, 1, 1},
    {5, 0, 5, 5},
    // invalid sizes
    {-1, 5, 1, 1},
    {5, -1, 5, 5},
    {10, 5, 5, 10},
    {10, 5, 10, 5},
    // normal (valid) samples
    {1, 1, 1, 1},
    {10, 25, 10, 10},
    {25, 10, 30, 40},
    // (around the thread-block size 32)
    {31, 32, 31, 32},
    {32, 31, 32, 32},
    {33, 33, 33, 50},
    {20, 47, 32, 25}};

const vector<vector<int64_t>> matrix_size_range_64 = {
    // quick return
    {0, 5, 1, 1},
    {5, 0, 5, 5},
    // invalid sizes
    {-1, 5, 1, 1},
    {5, -1, 5, 5},
    {10, 5, 5, 10},
    {10, 5, 10, 5},
    // normal (valid) samples
    {1, 1, 1, 1},
    {10, 25, 10, 10},
    {25, 10, 30, 40},
    // (around the thread-block size 32)
    {31, 32, 31, 32},
    {32, 31, 32, 32},
    {33, 33, 33, 50},
    {20, 47, 32, 25}};

// for daily_lapack tests
const vector<vector<int>> large_matrix_size_range
    = {{512, 1000, 512, 600},
       {1500, 300, 1600, 1500},
       {2048, 2048, 2050, 2049},
       // more rows than the grid covers (the threads loop over them)
       {40000, 3, 40000, 40001}};

const vector<vector<int64_t>> large_matrix_size_range_64
    = {{512, 1000, 512, 600},
       {1500, 300, 1600, 1500},
       {2048, 2048, 2050, 2049},
       // more rows than the grid covers (the threads loop over them)
       {40000, 3, 40000, 40001}};

// for weekly_lapack tests with more rows or columns than the grid covers (the threads loop over
// them)
const vector<vector<int>> huge_matrix_size_range
    = {{2100000, 1, 2100000, 2100000}, {1, 2100000, 1, 2}};

const vector<vector<int64_t>> huge_matrix_size_range_64
    = {{2100000, 1, 2100000, 2100000}, {1, 2100000, 1, 2}};

template <typename I>
Arguments lacpy_setup_arguments(lacpy_tuple<I> tup)
{
    vector<I> matrix_size = std::get<0>(tup);
    char uplo = std::get<1>(tup);

    Arguments arg;

    arg.set<I>("m", matrix_size[0]);
    arg.set<I>("n", matrix_size[1]);
    arg.set<I>("lda", matrix_size[2]);
    arg.set<I>("ldb", matrix_size[3]);
    arg.set<char>("uplo", uplo);

    arg.timing = 0;

    return arg;
}

template <typename I>
class LACPY_BASE : public ::TestWithParam<lacpy_tuple<I>>
{
protected:
    void TearDown() override
    {
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }

    template <typename T>
    void run_tests()
    {
        Arguments arg = lacpy_setup_arguments(this->GetParam());

        if(arg.peek<I>("m") == 0 && arg.peek<char>("uplo") == 'U')
            testing_lacpy_bad_arg<T, I>();

        testing_lacpy<T, I>(arg);
    }
};

class LACPY : public LACPY_BASE<rocblas_int>
{
};

class LACPY_64 : public LACPY_BASE<int64_t>
{
};

TEST_P(LACPY, __float)
{
    run_tests<float>();
}

TEST_P(LACPY, __double)
{
    run_tests<double>();
}

TEST_P(LACPY, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(LACPY, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

TEST_P(LACPY_64, __float)
{
    run_tests<float>();
}

TEST_P(LACPY_64, __double)
{
    run_tests<double>();
}

TEST_P(LACPY_64, __float_complex)
{
    run_tests<rocblas_float_complex>();
}

TEST_P(LACPY_64, __double_complex)
{
    run_tests<rocblas_double_complex>();
}

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         LACPY,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         LACPY,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         LACPY_64,
                         Combine(ValuesIn(large_matrix_size_range_64), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         LACPY_64,
                         Combine(ValuesIn(matrix_size_range_64), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_lapack,
                         LACPY,
                         Combine(ValuesIn(huge_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_lapack,
                         LACPY_64,
                         Combine(ValuesIn(huge_matrix_size_range_64), ValuesIn(uplo_range)));
