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

#include "common/lapack/testing_sytxx_hetxx.hpp"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
using namespace std;

typedef std::tuple<vector<int>, printable_char> sytrd_tuple;

// each matrix_size_range is a {n, lda}

// case when n = 0 and uplo = U will also execute the bad arguments test
// (null handle, null pointers and invalid values)

const vector<printable_char> uplo_range = {'L', 'U'};

// for checkin_lapack tests
const vector<vector<int>> matrix_size_range = {
    // quick return
    {0, 1},
    // invalid
    {-1, 1},
    {20, 5},
    // normal (valid) samples
    {50, 50},
    {70, 100},
    {130, 130},
    {150, 200}};

// for daily_lapack tests
const vector<vector<int>> large_matrix_size_range = {
    {152, 152},
    {640, 640},
    {1000, 1024},
};
// for weekly_lapack tests
const vector<vector<int>> large_batch_matrix_size_range = {
    {17, 17},
    {65, 65},
};

// value larger than  xxTRD_xxTD2_SWITCHSIZE
const vector<vector<int>> medium_batch_matrix_size_range = {
    {257, 257},
};

Arguments sytrd_setup_arguments(sytrd_tuple tup)
{
    vector<int> matrix_size = std::get<0>(tup);
    char uplo = std::get<1>(tup);

    Arguments arg;

    arg.set<rocblas_int>("n", matrix_size[0]);
    arg.set<rocblas_int>("lda", matrix_size[1]);

    arg.set<char>("uplo", uplo);

    // only testing standard use case/defaults for strides

    arg.timing = 0;

    return arg;
}

template <bool BLOCKED, int BATCH_COUNT = 3>
class SYTXX_HETXX : public ::TestWithParam<sytrd_tuple>
{
protected:
    void TearDown() override
    {
        ASSERT_EQ(hipGetLastError(), hipSuccess);
    }

    template <bool BATCHED, bool STRIDED, typename T>
    void run_tests()
    {
        Arguments arg = sytrd_setup_arguments(GetParam());

        if(arg.peek<char>("uplo") == 'U' && arg.peek<rocblas_int>("n") == 0)
            testing_sytxx_hetxx_bad_arg<BATCHED, STRIDED, BLOCKED, T>();

        arg.batch_count = (BATCHED || STRIDED ? BATCH_COUNT : 1);
        testing_sytxx_hetxx<BATCHED, STRIDED, BLOCKED, T>(arg);
    }
};

class SYTD2 : public SYTXX_HETXX<false>
{
};

class HETD2 : public SYTXX_HETXX<false>
{
};

class SYTRD : public SYTXX_HETXX<true>
{
};

class HETRD : public SYTXX_HETXX<true>
{
};

// large batch count

int constexpr BATCH_COUNT_LARGE = (64 * 1024 + 1);
class SYTD2_LARGE_BATCH : public SYTXX_HETXX<false, BATCH_COUNT_LARGE>
{
};
class HETD2_LARGE_BATCH : public SYTXX_HETXX<false, BATCH_COUNT_LARGE>
{
};
class SYTRD_LARGE_BATCH : public SYTXX_HETXX<true, BATCH_COUNT_LARGE>
{
};
class HETRD_LARGE_BATCH : public SYTXX_HETXX<true, BATCH_COUNT_LARGE>
{
};

int constexpr BATCH_COUNT_MEDIUM = (10 * 1024 + 1);
class SYTD2_MEDIUM_BATCH : public SYTXX_HETXX<false, BATCH_COUNT_MEDIUM>
{
};
class HETD2_MEDIUM_BATCH : public SYTXX_HETXX<false, BATCH_COUNT_MEDIUM>
{
};
class SYTRD_MEDIUM_BATCH : public SYTXX_HETXX<true, BATCH_COUNT_MEDIUM>
{
};
class HETRD_MEDIUM_BATCH : public SYTXX_HETXX<true, BATCH_COUNT_MEDIUM>
{
};

// non-batch tests

TEST_P(SYTD2, __float)
{
    run_tests<false, false, float>();
}

TEST_P(SYTD2, __double)
{
    run_tests<false, false, double>();
}

TEST_P(HETD2, __float_complex)
{
    run_tests<false, false, rocblas_float_complex>();
}

TEST_P(HETD2, __double_complex)
{
    run_tests<false, false, rocblas_double_complex>();
}

TEST_P(SYTRD, __float)
{
    run_tests<false, false, float>();
}

TEST_P(SYTRD, __double)
{
    run_tests<false, false, double>();
}

TEST_P(HETRD, __float_complex)
{
    run_tests<false, false, rocblas_float_complex>();
}

TEST_P(HETRD, __double_complex)
{
    run_tests<false, false, rocblas_double_complex>();
}

// batched tests

TEST_P(SYTD2, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTD2, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETD2, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETD2, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}

TEST_P(SYTRD, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTRD, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETRD, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETRD, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}

// large batched cases

TEST_P(SYTD2_LARGE_BATCH, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTD2_LARGE_BATCH, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETD2_LARGE_BATCH, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETD2_LARGE_BATCH, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}

TEST_P(SYTRD_LARGE_BATCH, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTRD_LARGE_BATCH, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETRD_LARGE_BATCH, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETRD_LARGE_BATCH, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}

// medium batched cases

TEST_P(SYTD2_MEDIUM_BATCH, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTD2_MEDIUM_BATCH, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETD2_MEDIUM_BATCH, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETD2_MEDIUM_BATCH, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}

TEST_P(SYTRD_MEDIUM_BATCH, batched__float)
{
    run_tests<true, true, float>();
}

TEST_P(SYTRD_MEDIUM_BATCH, batched__double)
{
    run_tests<true, true, double>();
}

TEST_P(HETRD_MEDIUM_BATCH, batched__float_complex)
{
    run_tests<true, true, rocblas_float_complex>();
}

TEST_P(HETRD_MEDIUM_BATCH, batched__double_complex)
{
    run_tests<true, true, rocblas_double_complex>();
}
// strided_batched cases

TEST_P(SYTD2, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTD2, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETD2, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETD2, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

TEST_P(SYTRD, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTRD, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETRD, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETRD, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

// large strided-batched cases

TEST_P(SYTD2_LARGE_BATCH, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTD2_LARGE_BATCH, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETD2_LARGE_BATCH, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETD2_LARGE_BATCH, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

TEST_P(SYTRD_LARGE_BATCH, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTRD_LARGE_BATCH, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETRD_LARGE_BATCH, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETRD_LARGE_BATCH, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

// medium strided-batched cases

TEST_P(SYTD2_MEDIUM_BATCH, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTD2_MEDIUM_BATCH, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETD2_MEDIUM_BATCH, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETD2_MEDIUM_BATCH, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

TEST_P(SYTRD_MEDIUM_BATCH, strided_batched__float)
{
    run_tests<false, true, float>();
}

TEST_P(SYTRD_MEDIUM_BATCH, strided_batched__double)
{
    run_tests<false, true, double>();
}

TEST_P(HETRD_MEDIUM_BATCH, strided_batched__float_complex)
{
    run_tests<false, true, rocblas_float_complex>();
}

TEST_P(HETRD_MEDIUM_BATCH, strided_batched__double_complex)
{
    run_tests<false, true, rocblas_double_complex>();
}

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         SYTD2,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         SYTD2,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         HETD2,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         HETD2,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         SYTRD,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         SYTRD,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         HETRD,
                         Combine(ValuesIn(large_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack,
                         HETRD,
                         Combine(ValuesIn(matrix_size_range), ValuesIn(uplo_range)));

// weekly large batch tests

INSTANTIATE_TEST_SUITE_P(weekly_large_batch,
                         SYTD2_LARGE_BATCH,
                         Combine(ValuesIn(large_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_large_batch,
                         HETD2_LARGE_BATCH,
                         Combine(ValuesIn(large_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_large_batch,
                         SYTRD_LARGE_BATCH,
                         Combine(ValuesIn(large_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_large_batch,
                         HETRD_LARGE_BATCH,
                         Combine(ValuesIn(large_batch_matrix_size_range), ValuesIn(uplo_range)));

// weekly medium batch tests

INSTANTIATE_TEST_SUITE_P(weekly_medium_batch,
                         SYTD2_MEDIUM_BATCH,
                         Combine(ValuesIn(medium_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_medium_batch,
                         HETD2_MEDIUM_BATCH,
                         Combine(ValuesIn(medium_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_medium_batch,
                         SYTRD_MEDIUM_BATCH,
                         Combine(ValuesIn(medium_batch_matrix_size_range), ValuesIn(uplo_range)));

INSTANTIATE_TEST_SUITE_P(weekly_medium_batch,
                         HETRD_MEDIUM_BATCH,
                         Combine(ValuesIn(medium_batch_matrix_size_range), ValuesIn(uplo_range)));
