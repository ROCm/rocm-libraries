// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Writes a complex tensor B as the rows of real 2 x 2 blocks, so that a complex contraction can
// run on a real contraction kernel.
//
// The parts, in the order a call goes through them:
//
//   ComplexExpand               what is computed for one number of B: its two rows
//   make_complex_prepare_plan   where every number is read and written: the layout   (host)
//   launch_complex_prepare      checks the plan, picks the load width and the grid   (host)
//   kernel_complex_prepare      the loop over all numbers                            (device)
//
// Words used in this file:
//
//   mode    one index of the tensor, with a length and a stride; strides count complex numbers
//   line    one pass along the innermost mode, with all other indices fixed
//   load    V numbers that are neighbours in memory, read and written together; V is 1, 2 or 4
//   run     up to 8 loads that follow each other in a line; one work item of a thread

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ck/ck.hpp"
#include "ck/stream_config.hpp"
#include "ck/host_utility/kernel_launch.hpp"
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

namespace device {

// Where the kernel reads and writes: the layout of one elementwise step over complex numbers,
// with one input and outputs that all have the same strides. The modes are ordered outermost
// first, so mode nd - 1 is the innermost one, the one with the smallest output stride.
//
// Fill it with make_complex_prepare_plan. The kernel checks nothing itself and relies on what
// that function guarantees (complex_prepare_plan_is_runnable is the same list as code):
//
//   1 <= nd <= kMaxDims
//   len[d] >= 1, in[d] >= 1 and out[d] >= 1 for every mode d < nd
//   total is the product of the lengths, or 0 for a tensor without elements
//   total <= kComplexPrepareMaxTotal, and the offset of the last element fits into index_t
struct ComplexPreparePlan
{
    // Enough for B of a contraction with 6 N modes and 6 K modes.
    static constexpr int kMaxDims = 12;

    int nd                = 1;   // modes left after dropping and merging
    index_t len[kMaxDims] = {1}; // length of each mode
    index_t in[kMaxDims]  = {1}; // stride of each mode in the input
    index_t out[kMaxDims] = {1}; // stride of each mode in every output
    index_t total         = 1;   // number of complex numbers
};

// The most complex numbers a plan holds. The kernel's loop counter goes up to the number of
// elements plus one step of at most 2^20, so the number stays 2^21 below the largest index_t.
inline constexpr std::int64_t kComplexPrepareMaxTotal =
    std::int64_t{std::numeric_limits<index_t>::max()} - (std::int64_t{1} << 21);

// Fills the plan from the modes of a tensor, given in any order. Modes of length 1 are dropped,
// and two modes become one when the outer one continues the inner one in the input and in the
// output, so a tensor that is contiguous in both is a single mode:
//
//   lengths {4, 5, 6}, strides {30, 6, 1} in both            one mode of 120 numbers
//   lengths {4, 6}, strides {1, 4} in, {6, 1} out            two modes (a transpose)
//
// Returns false, and leaves the plan as it was, for a layout the kernel can't run: more than
// kMaxDims modes left after merging, a mode longer than 1 with a stride below 1, a size or an
// offset that doesn't fit into index_t, or an output stride below the length times the stride
// of the next mode inside it. With such a stride two elements of the output can be at one
// place, and two threads would write it. (A few layouts where every element has its own place
// are refused too, such as lengths 2 and 2 with output strides 3 and 2.)
inline bool make_complex_prepare_plan(const std::vector<std::int64_t>& lengths,
                                      const std::vector<std::int64_t>& in_strides,
                                      const std::vector<std::int64_t>& out_strides,
                                      ComplexPreparePlan& plan)
{
    struct Mode
    {
        std::int64_t len, in, out;
    };

    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    const std::int64_t max_total = kComplexPrepareMaxTotal;

    if(in_strides.size() != lengths.size() || out_strides.size() != lengths.size())
    {
        return false;
    }

    // 1. Check every mode, in 64 bits so that nothing overflows, and keep those longer than 1.
    //    The spans are the offsets of the last element in the input and in the output.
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

    ComplexPreparePlan result;
    result.total = static_cast<index_t>(total);
    if(total == 0)
    {
        plan = result;
        return true;
    }

    // 2. Sort outermost first, then merge. A mode `inner` continues into the mode `outer`
    //    before it when one step of outer is the whole length of inner, in the input and in
    //    the output; then the two are one mode:
    //
    //      inner  = (len 4, stride 1)     0 1 2 3
    //      outer  = (len 3, stride 4)     0       4       8        4 == 4 * 1: no gap, merge
    //      merged = (len 12, stride 1)    0 1 2 ... 11
    //
    //    A mode outside these 12 numbers, by its output stride:
    //
    //      stride 24    0 ... 11, gap, 24 ... 35                   24 > 12 * 1: keep both
    //      stride 8     0 ... 11 and 8 ... 19 share 8 ... 11       8 < 12 * 1: refuse
    std::stable_sort(modes.begin(), modes.end(), [](const Mode& a, const Mode& b) {
        return a.out != b.out ? a.out > b.out : a.in > b.in;
    });

    std::vector<Mode> merged;
    for(const Mode& inner : modes)
    {
        if(!merged.empty())
        {
            Mode& outer = merged.back();
            // Two threads would write one place: inner reaches into the next step of outer.
            if(outer.out < inner.out * inner.len)
            {
                return false;
            }
            if(outer.out == inner.out * inner.len && outer.in == inner.in * inner.len)
            {
                outer = Mode{outer.len * inner.len, inner.in, inner.out};
                continue;
            }
        }
        merged.push_back(inner);
    }
    if(merged.size() > static_cast<std::size_t>(ComplexPreparePlan::kMaxDims))
    {
        return false;
    }

    // 3. Store. With no mode left the tensor is one number, and the plan keeps its one mode of
    //    length 1.
    result.nd = std::max(1, static_cast<int>(merged.size()));
    for(std::size_t d = 0; d < merged.size(); ++d)
    {
        result.len[d] = static_cast<index_t>(merged[d].len);
        result.in[d]  = static_cast<index_t>(merged[d].in);
        result.out[d] = static_cast<index_t>(merged[d].out);
    }
    plan = result;
    return true;
}

// Whether the kernel can run this plan: the list above ComplexPreparePlan. A plan filled by
// hand that fails it would make the kernel write only a part of the output and report no error.
inline bool complex_prepare_plan_is_runnable(const ComplexPreparePlan& plan)
{
    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    if(plan.total < 0 || plan.nd < 1 || plan.nd > ComplexPreparePlan::kMaxDims)
    {
        return false;
    }
    std::int64_t count = 1, in_span = 0, out_span = 0;
    for(int d = 0; d < plan.nd; ++d)
    {
        if(plan.len[d] < 1 || plan.in[d] < 1 || plan.out[d] < 1)
        {
            return false;
        }
        count *= plan.len[d];
        in_span += std::int64_t{plan.len[d] - 1} * plan.in[d];
        out_span += std::int64_t{plan.len[d] - 1} * plan.out[d];
        if(count > kComplexPrepareMaxTotal || in_span > max_index || out_span > max_index)
        {
            return false;
        }
    }
    return plan.total == 0 || plan.total == count;
}

// The complex numbers the kernel loads and stores at once: 32 bytes, as two 16-byte loads.
template <typename R>
inline constexpr int kComplexPrepareWidth = sizeof(R) == 4 ? 4 : 2;

// V complex numbers that are neighbours in memory.
template <typename C, int V>
struct alignas(16) ComplexPack
{
    C e[V];
};

// How many complex numbers per load the kernel can take for this plan and these pointers: the
// full width when the innermost mode is contiguous in the input and in the outputs, the full
// width divides its length and every other stride, and the pointers are aligned to 16 bytes.
// Every load then starts at a multiple of the width and is aligned. Otherwise 1, which gives
// the same numbers and is only slower.
template <typename R>
int complex_prepare_load_width(const ComplexPreparePlan& plan,
                               const complex_t<R>* p_x,
                               const complex_t<R>* p_y0,
                               const complex_t<R>* p_y1)
{
    constexpr int V = kComplexPrepareWidth<R>;
    const int last  = plan.nd - 1;
    bool wide       = plan.in[last] == 1 && plan.out[last] == 1 && plan.len[last] % V == 0;
    for(int d = 0; d < last; ++d)
    {
        wide = wide && plan.in[d] % V == 0 && plan.out[d] % V == 0;
    }
    for(const complex_t<R>* p : {p_x, p_y0, p_y1})
    {
        wide = wide &&
               reinterpret_cast<std::uintptr_t>(p) % alignof(ComplexPack<complex_t<R>, V>) == 0;
    }
    return wide ? V : 1;
}

// y0, y1 = op(x) for every complex number of the plan's tensor. op is called as
// op(y0, y1, x), like the operators of DeviceElementwise with one input and two outputs.
// V is 1, or what complex_prepare_load_width allows; V * run divides the innermost length.
//
// DeviceElementwiseImpl can do the same step. This kernel is used because it is faster for this
// one case; it only takes complex_t, one input, and outputs that share one layout.
//
// How the numbers are cut into work items, for a line of 48 numbers with V = 4 and run = 2:
//
//   line    | run 0       | run 1       | run 2       | run 3       | run 4       | run 5       |
//           | load  load  | load  load  | load  load  | load  load  | load  load  | load  load  |
//
// A work item is one run. Thread t of T takes the items t, t + T, t + 2T, ..., so a tensor of
// any size runs on a grid of any size. For each item the kernel finds
//   (1) its line and its first number in that line,
//   (2) where the line starts, from its index in every other mode, by division,
//   (3) and then does the loads of the run, moving only pointers.
template <typename R, typename Op, int V>
__global__ void
#if CK_USE_LAUNCH_BOUNDS
__launch_bounds__(CK_MAX_THREAD_PER_BLOCK, CK_MIN_BLOCK_PER_CU)
#endif
    kernel_complex_prepare(const complex_t<R>* p_x,
                           complex_t<R>* p_y0,
                           complex_t<R>* p_y1,
                           const ComplexPreparePlan plan,
                           const index_t run,
                           const Op op)
{
    using C                      = complex_t<R>;
    const int last               = plan.nd - 1; // the innermost mode
    const index_t items_per_line = plan.len[last] / (V * run);
    const index_t num_items      = plan.total / (V * run);
    const index_t x_stride       = plan.in[last] * V; // from one load to the next
    const index_t y_stride       = plan.out[last] * V;
    const index_t num_threads    = static_cast<index_t>(gridDim.x * blockDim.x);
    const index_t first_item     = static_cast<index_t>(blockIdx.x * blockDim.x + threadIdx.x);
    for(index_t item = first_item; item < num_items; item += num_threads)
    {
        // (1) The line of this item, counted over all other modes, and the item's first
        //     number in it.
        index_t line        = item / items_per_line;
        const index_t first = (item - line * items_per_line) * run * V;
        index_t x_offset    = first * plan.in[last];
        index_t y_offset    = first * plan.out[last];

        // (2) The index of the line in every other mode, innermost first. The outermost mode
        //     takes what is left, without a division.
        for(int d = last - 1; d > 0; --d)
        {
            const index_t rest  = line / plan.len[d];
            const index_t index = line - rest * plan.len[d];
            x_offset += index * plan.in[d];
            y_offset += index * plan.out[d];
            line = rest;
        }
        if(last >= 1)
        {
            x_offset += line * plan.in[0];
            y_offset += line * plan.out[0];
        }

        // (3) The loads of the run.
        const C* x = p_x + x_offset;
        C* y0      = p_y0 + y_offset;
        C* y1      = p_y1 + y_offset;
        for(index_t load = 0; load < run; ++load, x += x_stride, y0 += y_stride, y1 += y_stride)
        {
            if constexpr(V == 1)
            {
                const C v = *x;
                op(*y0, *y1, v);
            }
            else
            {
                // Copies, not casts of the pointers: reading complex numbers through a pointer
                // to another type is undefined behaviour. The compiler makes the same 16-byte
                // loads and stores of them, because complex_prepare_load_width has checked
                // that the pointers are aligned.
                constexpr std::size_t kAlign = alignof(ComplexPack<C, V>);
                ComplexPack<C, V> v, r0, r1;
                __builtin_memcpy(&v, __builtin_assume_aligned(x, kAlign), sizeof(v));
                // An operator may take the V numbers of a load together.
                if constexpr(requires { op.template Batch<V>(r0.e, r1.e, v.e); })
                {
                    op.template Batch<V>(r0.e, r1.e, v.e);
                }
                else
                {
#pragma unroll
                    for(int k = 0; k < V; ++k)
                    {
                        op(r0.e[k], r1.e[k], v.e[k]);
                    }
                }
                __builtin_memcpy(__builtin_assume_aligned(y0, kAlign), &r0, sizeof(r0));
                __builtin_memcpy(__builtin_assume_aligned(y1, kAlign), &r1, sizeof(r1));
            }
        }
    }
}

// Starts y0, y1 = op(x) on stream_config.stream_id_ and returns without waiting for it, so the
// three buffers must stay allocated until the stream has run it. (With
// stream_config.time_kernel_ set it runs several times and waits, like every CK kernel.)
// p_x, p_y0 and p_y1 point to the first complex number of the input and of the two outputs;
// the outputs must not overlap each other or the input. The buffers must hold everything the
// plan reaches: the launch doesn't know their sizes.
//
// Throws std::runtime_error, before anything runs, for a plan that make_complex_prepare_plan
// would not have filled and for a null pointer. A plan without elements does nothing.
template <typename R, typename Op>
void launch_complex_prepare(const StreamConfig& stream_config,
                            const ComplexPreparePlan& plan,
                            const complex_t<R>* p_x,
                            complex_t<R>* p_y0,
                            complex_t<R>* p_y1,
                            const Op& op)
{
    if(!complex_prepare_plan_is_runnable(plan))
    {
        throw std::runtime_error(
            "launch_complex_prepare: the plan was not filled by make_complex_prepare_plan");
    }
    if(plan.total == 0)
    {
        return;
    }
    // A null pointer would stop the program with a memory fault on the device.
    if(p_x == nullptr || p_y0 == nullptr || p_y1 == nullptr)
    {
        throw std::runtime_error("launch_complex_prepare: a null pointer");
    }

    constexpr int V            = kComplexPrepareWidth<R>;
    constexpr index_t kMaxRun  = 8;
    constexpr index_t kBlock   = CK_MAX_THREAD_PER_BLOCK;
    constexpr index_t kMaxGrid = 4096;
    static_assert(kMaxGrid * kBlock <= (index_t{1} << 20),
                  "kComplexPrepareMaxTotal leaves room for one step of 2^20 threads");

    // The widest load the layout and the pointers allow: V or 1.
    const index_t width = complex_prepare_load_width(plan, p_x, p_y0, p_y1);

    // The longest run, up to kMaxRun loads, that divides the loads of a line. kMaxRun is a power
    // of two, so this is their greatest common divisor.
    const index_t run = std::gcd(plan.len[plan.nd - 1] / width, kMaxRun);

    // One thread for each work item, in up to kMaxGrid blocks; with more items than that,
    // every thread takes several.
    const index_t num_items = plan.total / (width * run);
    const dim3 grid(static_cast<unsigned>(std::min(kMaxGrid, (num_items + kBlock - 1) / kBlock)));
    const dim3 block(static_cast<unsigned>(kBlock));

    launch_and_time_kernel(stream_config,
                           width == V ? kernel_complex_prepare<R, Op, V>
                                      : kernel_complex_prepare<R, Op, 1>,
                           grid,
                           block,
                           0,
                           p_x,
                           p_y0,
                           p_y1,
                           plan,
                           run,
                           op);
}

} // namespace device

} // namespace tensor_operation
} // namespace ck
