// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gtest/gtest.h"
#include "ck/ck.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "ck/tensor_operation/gpu/device/complex_prepare.hpp"
#include "complex_test_data.hpp"

namespace {

using ck::complex_t;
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

} // namespace
