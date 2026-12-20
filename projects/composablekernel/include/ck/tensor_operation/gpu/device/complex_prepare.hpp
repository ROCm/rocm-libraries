// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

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
template <typename R>
struct ComplexExpand
{
    __host__ __device__ constexpr ComplexExpand(const complex_t<R>& alpha, bool conj_a, bool conj_b)
        : alpha_{alpha}, conj_a_{conj_a}, conj_b_{conj_b}
    {
    }

    __host__ __device__ void
    operator()(complex_t<R>& row0, complex_t<R>& row1, const complex_t<R>& b) const
    {
        Rows(alpha_ * (conj_b_ ? conj(b) : b), row0, row1);
    }

    // The two rows for t = alpha * opB(b).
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

    complex_t<R> alpha_;
    bool conj_a_;
    bool conj_b_;
};

} // namespace element_wise

namespace device {

// The layout of one elementwise step over complex numbers: one input, and outputs that all have
// the same strides. Strides count complex numbers. Mode nd - 1 is the innermost one, the one with
// the smallest output stride.
struct ComplexPreparePlan
{
    static constexpr int kMaxDims = 12;

    int nd                = 1;
    index_t len[kMaxDims] = {1};
    index_t in[kMaxDims]  = {1};
    index_t out[kMaxDims] = {1};
    index_t total         = 1; // number of complex numbers
};

// Fills the plan from the modes of a tensor, given in any order. Modes of length 1 are dropped,
// and two modes become one when the outer one continues the inner one in the input and in the
// output, s a tensor that is contiguous in both is a single mode.
//
// Return false, and leaves the plan as it was, for a lyout the kernel can't run: more than
// kMaxDims modes left after merging, a mode longer than 1 with a stride below 1, or a size or
// an offset that doesn't fit into index_t.
inline bool make_complex_prepare_plan(const std::vector<std::int64_t>& lengths,
                                      const std::vector<std::int64_t>& in_strides,
                                      const std::vector<std::int64_t>& out_strides,
                                      ComplexPreparePlan& plan)
{
    struct Mode
    {
        std::int64_t len, in, out;
    };

    // The kernel's loop counter goes up to the number of elements plus one step of at most
    // 2^20, so the number of elements stays 2^21 below the largest index_t.
    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    const std::int64_t max_total = max_index - (std::int64_t{1} << 21);

    if(in_strides.size() != lengths.size() || out_strides.size() != lengths.size())
    {
        return false;
    }

    std::vector<Mode> modes;
    std::int64_t total = 1, in_span = 0, out_span = 0;
    for(std::size_t d = 0; d < lengths.size(); ++d)
    {
        const Mode m{lengths[d], in_strides[d], out_strides[d]};
        if(m.len < 0 || m.len > max_total)
        {
            return false;
        }
        if(m.len == 0)
        {
            total = 0;
        }
        if(m.len < 2)
        {
            continue;
        }
        if(m.in < 1 || m.out < 1 || m.in > max_index || m.out > max_index)
        {
            return false;
        }
        total *= m.len;
        in_span += (m.len - 1) * m.in;
        out_span += (m.len - 1) * m.out;
        if(total > max_total || in_span > max_index || out_span > max_index)
        {
            return false;
        }
        modes.push_back(m);
    }

    ComplexPreparePlan p;
    p.total = static_cast<index_t>(total);
    if(total == 0)
    {
        plan = p;
        return true;
    }

    // Outermost first. Mode x continues into the mode q before it when one step of q is the
    // whole length of x, in the input and in the output; then the two are one mode:
    //
    //   x = (len 4, stride 1)    0 1 2 3
    //   q = (len 3, stride 4)    0       4       8         4 == 4 * 1: no gap, merge
    //   q + x = (len 12, stride 1)  0 1 2 ... 11
    //
    //   a mode with stride 24 after them: 0 ... 11, gap, 24 ... 35    24 != 12 * 1: keep
    std::stable_sort(modes.begin(), modes.end(), [](const Mode& x, const Mode& y) {
        return x.out != y.out ? x.out > y.out : x.in > y.in;
    });

    std::vector<Mode> merged;

    for(const Mode& x : modes)
    {
        if(!merged.empty())
        {
            Mode& q = merged.back();
            if(q.out == x.out * x.len && q.in == x.in * x.len)
            {
                q = Mode{q.len * x.len, x.in, x.out};
                continue;
            }
        }
        merged.push_back(x);
    }
    if(merged.size() > static_cast<std::size_t>(ComplexPreparePlan::kMaxDims))
    {
        return false;
    }
    if(!merged.empty())
    {
        p.nd = static_cast<int>(merged.size());
    }
    for(std::size_t d = 0; d < merged.size(); ++d)
    {
        p.len[d] = static_cast<index_t>(merged[d].len);
        p.in[d]  = static_cast<index_t>(merged[d].in);
        p.out[d] = static_cast<index_t>(merged[d].out);
    }
    plan = p;
    return true;
}

} // namespace device

} // namespace tensor_operation
} // namespace ck
