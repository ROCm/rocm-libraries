// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/ck.hpp"
#include "ck/utility/dtype_complex.hpp"

namespace ck {
namespace tensor_operation {
namespace element_wise {

// Turns one complex number of B into the two rows of a real 2 x 2 block, so that a complex
// contraction can run as a real one:
//
//   complex:  D[m, n]    = sum over k    of opA(A[m, k]) * t[n, k],   t = alpha * opB(B[n, k])
//   real:     D[m, n, q] = sum over k, p of A[m, k, p] * Bx[n, q, k, p]
//
// A and D are the complex buffers read as real numbers with one more mode of length 2 (p and
// q: 0 is the real part, 1 the imaginary part). Row q of the block is the pair of real numbers
// that gives part q of the product when multiplied with (real, imag) of A[m, k]:
//
//                 row 0          row 1
//   A as it is    conj(t)        i * conj(t)
//   conj(A)       t              -i * t
//
// So alpha and both conjugations cost nothing in the contraction. This is the row variant of
// the 1m method (Van Zee, SIAM J. Sci. Comput. 42, 2020, https://doi.org/10.1137/19M1282040).
//
// Example, A as it is: alpha = 2 + i and b = 3 + 4i give t = 2 + 11i, so row 0 = (2, -11) and
// row 1 = (11, 2). For a = 1 + 2i, stored as (1, 2):
//
//   (1, 2) . row 0 = 2 - 22 = -20       (1, 2) . row 1 = 11 + 4 = 15       a * t = -20 + 15i
template <typename R>
struct ComplexExpand
{
    __host__ __device__ constexpr ComplexExpand(const complex_t<R>& alpha, bool conj_a, bool conj_b)
        : alpha_{alpha}, conj_a_{conj_a}, conj_b_{conj_b}
    {
    }

    // The two rows for t = alpha * opB(b): the table above.
    __host__ __device__ constexpr void
    Rows(const complex_t<R>& t, complex_t<R>& row0, complex_t<R>& row1) const
    {
        if(conj_a_)
        {
            row0 = t;
            row1 = complex_t<R>{t.imag, -t.real};
        }
        else
        {
            row0 = complex_t<R>{t.real, -t.imag};
            row1 = complex_t<R>{t.imag, t.real};
        }
    }

    // The rows of one number.
    __host__ __device__ void
    operator()(complex_t<R>& row0, complex_t<R>& row1, const complex_t<R>& b) const
    {
        Rows(alpha_ * (conj_b_ ? conj(b) : b), row0, row1);
    }

    // The rows of the V numbers of one load, with one check for infinity and NaN in place of V.
    // The result has the bits that V calls of operator() give (the sign of a NaN may differ).
    template <int V>
    __host__ __device__ void
    Batch(complex_t<R>* row0, complex_t<R>* row1, const complex_t<R>* b) const
    {
        // 1. Every product in Kahan's form. This is what operator* of complex_t returns when
        //    its result is finite.
        complex_t<R> t[V];
        R sum = R{0};
#pragma unroll
        for(int k = 0; k < V; ++k)
        {
            t[k] = complex_impl::kahan_multiply(alpha_, conj_b_ ? conj(b[k]) : b[k]);
            sum += t[k].real + t[k].imag;
        }
        // 2. One check for all of them. A part that is infinite or NaN makes the sum infinite
        //    or NaN, so a finite sum says that every product is what operator* returns.
        //    Otherwise all V are computed again with operator*; a sum of finite parts that
        //    overflows only costs this second pass.
        if(!__builtin_isfinite(sum))
        {
#pragma unroll
            for(int k = 0; k < V; ++k)
            {
                t[k] = alpha_ * (conj_b_ ? conj(b[k]) : b[k]);
            }
        }
        // 3. The rows.
#pragma unroll
        for(int k = 0; k < V; ++k)
        {
            Rows(t[k], row0[k], row1[k]);
        }
    }

    complex_t<R> alpha_;
    bool conj_a_;
    bool conj_b_;
};

} // namespace element_wise
} // namespace tensor_operation
} // namespace ck
