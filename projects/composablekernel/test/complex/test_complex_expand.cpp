// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "ck/ck.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "ck/tensor_operation/gpu/device/complex_prepare.hpp"
#include "complex_test_data.hpp"

namespace {

using ck::complex_t;
using ck::tensor_operation::device::ComplexPreparePlan;
using ck::tensor_operation::device::make_complex_prepare_plan;
using ck::tensor_operation::element_wise::ComplexExpand;
using ck_complex_test::same_bits;

template <typename T>
class ComplexExpandOperator : public ::testing::Test
{
};

using ComponentTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(ComplexExpandOperator, ComponentTypes);

// alpha = 2 + i and b = 3 + 4i, worked out by hand:
//   alpha * b       = (2*3 - 1*4) + (2*4 + 1*3)i = 2 + 11i
//   alpha * conj(b) = (2*3 + 1*4) + (-2*4 + 1*3)i = 10 - 5i
TYPED_TEST(ComplexExpandOperator, RowsWorkedOutByHand)
{
    using T = TypeParam;
    using C = complex_t<T>;
    const C alpha{T{2}, T{1}};
    const C b{T{3}, T{4}};
    C row0, row1;

    // A as it is: conj(t) and i * conj(t).
    ComplexExpand<T>{alpha, false, false}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{2}, T{-11}}));
    EXPECT_TRUE(same_bits(row1, C{T{11}, T{2}}));

    // conj(A): t and -i * t.
    ComplexExpand<T>{alpha, true, false}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{2}, T{11}}));
    EXPECT_TRUE(same_bits(row1, C{T{11}, T{-2}}));

    // conj(B), A as it is.
    ComplexExpand<T>{alpha, false, true}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{10}, T{5}}));
    EXPECT_TRUE(same_bits(row1, C{T{-5}, T{10}}));

    // conj(B) and conj(A).
    ComplexExpand<T>{alpha, true, true}(row0, row1, b);
    EXPECT_TRUE(same_bits(row0, C{T{10}, T{-5}}));
    EXPECT_TRUE(same_bits(row1, C{T{-5}, T{-10}}));
}

// What the rows are for: the real pair (real, imag) of a, multiplied with row q, is part q of
// the complex product opA(a) * alpha * opB(b). Small integers, so every result is exact, and the
// expected product is written out in integers.
TYPED_TEST(ComplexExpandOperator, RowsGiveTheComplexProduct)
{
    using T  = TypeParam;
    using C  = complex_t<T>;
    long bad = 0;
    for(int conj = 0; conj < 4; ++conj)
    {
        const bool conj_a = (conj & 1) != 0, conj_b = (conj & 2) != 0;
        for(int i = 0; i < 6 * 6 * 6 * 6 * 6 * 6; ++i)
        {
            // Six digits of i in base 6, each moved to -3 ... 2.
            int d[6], r = i;
            for(int& x : d)
            {
                x = r % 6 - 3;
                r /= 6;
            }
            const int ar = d[0], ai = conj_a ? -d[1] : d[1];
            const int br = d[2], bi = conj_b ? -d[3] : d[3];
            const int tr = d[4] * br - d[5] * bi, ti = d[4] * bi + d[5] * br; // alpha * opB(b)
            const int re = ar * tr - ai * ti, im = ar * ti + ai * tr;         // opA(a) * t

            C row0, row1;
            ComplexExpand<T>{C{T(d[4]), T(d[5])}, conj_a, conj_b}(row0, row1, C{T(d[2]), T(d[3])});
            const T a_real = T(d[0]), a_imag = T(d[1]); // a as it is stored
            const C got{a_real * row0.real + a_imag * row0.imag,
                        a_real * row1.real + a_imag * row1.imag};
            bad += got == C{T(re), T(im)} ? 0 : 1;
        }
    }
    EXPECT_EQ(bad, 0);
}

using Modes = std::vector<std::int64_t>;

// The plan as lists, outermost mode first.
struct PlanLists
{
    Modes len, in, out;
    bool operator==(const PlanLists&) const = default;
};

PlanLists lists(const ComplexPreparePlan& p)
{
    PlanLists l;
    for(int d = 0; d < p.nd; ++d)
    {
        l.len.push_back(p.len[d]);
        l.in.push_back(p.in[d]);
        l.out.push_back(p.out[d]);
    }
    return l;
}

TEST(ComplexPreparePlanTest, ContiguousTensorIsOneMode)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({4, 5, 6}, {30, 6, 1}, {30, 6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{120}, {1}, {1}}));
    EXPECT_EQ(p.total, 120);
}

// Column-major input, row-major output: the two modes are neighbours in the output only.
TEST(ComplexPreparePlanTest, TransposeKeepsBothModes)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({4, 6}, {1, 4}, {6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{4, 6}, {1, 4}, {6, 1}}));
    EXPECT_EQ(p.total, 24);
}

// Rows of 6 numbers that are 8 apart in the input: a row doesn't continue into the next one.
TEST(ComplexPreparePlanTest, PaddedInputKeepsBothModes)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({4, 6}, {8, 1}, {6, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{4, 6}, {8, 1}, {6, 1}}));
}

// The two inner modes merge (4 * 3 numbers, contiguous in both); the outer one has padding in
// the output (stride 24 for 12 numbers) and stays.
TEST(ComplexPreparePlanTest, MergesOnlyModesThatContinue)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({2, 3, 4}, {12, 4, 1}, {24, 4, 1}, p));
    EXPECT_EQ(lists(p), (PlanLists{{2, 12}, {12, 1}, {24, 1}}));
    EXPECT_EQ(p.total, 24);

    // The same modes given in another order.
    ComplexPreparePlan q;
    ASSERT_TRUE(make_complex_prepare_plan({4, 2, 3}, {1, 12, 4}, {1, 24, 4}, q));
    EXPECT_EQ(lists(q), lists(p));
}

TEST(ComplexPreparePlanTest, DropsModesOfLengthOne)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({1, 5, 1}, {7, 1, 9}, {3, 1, 2}, p));
    EXPECT_EQ(lists(p), (PlanLists{{5}, {1}, {1}}));

    // Strides of such modes are not looked at.
    ASSERT_TRUE(make_complex_prepare_plan({1, 1}, {0, -3}, {0, 0}, p));
    EXPECT_EQ(lists(p), (PlanLists{{1}, {1}, {1}}));
    EXPECT_EQ(p.total, 1);

    ASSERT_TRUE(make_complex_prepare_plan({}, {}, {}, p));
    EXPECT_EQ(p.total, 1);
}

TEST(ComplexPreparePlanTest, EmptyTensor)
{
    ComplexPreparePlan p;
    ASSERT_TRUE(make_complex_prepare_plan({3, 0}, {1, 3}, {1, 3}, p));
    EXPECT_EQ(p.total, 0);
}

// Modes of length 2, row-major in the output and column-major in the input: no two of them
// merge. 12 are the most the plan holds.
TEST(ComplexPreparePlanTest, TwelveModesAtMost)
{
    for(const int n : {12, 13})
    {
        Modes len(n, 2), in(n), out(n);
        for(int d = 0; d < n; ++d)
        {
            in[d]  = std::int64_t{1} << d;
            out[d] = std::int64_t{1} << (n - 1 - d);
        }
        ComplexPreparePlan p;
        EXPECT_EQ(make_complex_prepare_plan(len, in, out, p), n == 12);
        if(n == 12)
        {
            EXPECT_EQ(p.nd, 12);
            EXPECT_EQ(lists(p), (PlanLists{len, in, out}));
        }
    }
}

TEST(ComplexPreparePlanTest, RefusesWhatTheKernelCantRun)
{
    const std::int64_t k = std::int64_t{1} << 15;
    ComplexPreparePlan p;
    p.total = 77; // a refused layout leaves the plan as it was

    // 2^30 numbers fit, 2^31 don't.
    ComplexPreparePlan big;
    EXPECT_TRUE(make_complex_prepare_plan({k, k}, {k, 1}, {k, 1}, big));
    EXPECT_FALSE(make_complex_prepare_plan({2 * k, k}, {k, 1}, {k, 1}, p));
    // The last number of the input is at 3 * 2^30 + 1, above the largest index.
    EXPECT_FALSE(make_complex_prepare_plan({4, 2}, {k * k, 1}, {2, 1}, p));
    // The same in the output.
    EXPECT_FALSE(make_complex_prepare_plan({4, 2}, {2, 1}, {k * k, 1}, p));
    // A stride that is no index at all.
    EXPECT_FALSE(make_complex_prepare_plan({2, 2}, {4 * k * k, 1}, {2, 1}, p));
    // Strides below 1.
    EXPECT_FALSE(make_complex_prepare_plan({2, 2}, {0, 1}, {2, 1}, p));
    EXPECT_FALSE(make_complex_prepare_plan({2, 2}, {2, 1}, {2, -1}, p));
    // A negative length, and lists of different lengths.
    EXPECT_FALSE(make_complex_prepare_plan({2, -2}, {2, 1}, {2, 1}, p));
    EXPECT_FALSE(make_complex_prepare_plan({2, 2}, {2}, {2, 1}, p));
    EXPECT_EQ(p.total, 77);
}

} // namespace
