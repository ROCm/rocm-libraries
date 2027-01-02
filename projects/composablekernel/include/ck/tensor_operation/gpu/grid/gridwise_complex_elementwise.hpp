// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "ck/ck.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "ck/utility/magic_division.hpp"

namespace ck {
namespace tensor_operation {
namespace device {

// Where the kernel reads and writes: the layout of one elementwise step over complex numbers,
// with one input and outputs that all have the same strides. The modes are ordered outermost
// first, so mode nd - 1 is the innermost one, the one with the smallest output stride.
//
// Fill it with make_complex_elementwise_plan. The kernel checks nothing itself and relies on what
// that function guarantees (complex_elementwise_plan_is_runnable is the same list as code):
//
//   1 <= nd <= kMaxDims
//   len[d] >= 1, in[d] >= 1 and out[d] >= 1 for every mode d < nd
//   total is the product of the lengths, or 0 for a tensor without elements
//   total <= kComplexElementwiseMaxTotal, and the offset of the last element fits into index_t
struct ComplexElementwisePlan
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
inline constexpr std::int64_t kComplexElementwiseMaxTotal =
    std::int64_t{std::numeric_limits<index_t>::max()} - (std::int64_t{1} << 21);

// The divisors of the kernel's index code, prepared once on the host. The lengths are only known at
// run time, and such a division takes tens of instructions on the device; MDiv2 makes it a
// multiplication and a shift. It is exact for numbers below 2^31, and an item is always below
// kComplexElementwiseMaxTotal.
struct ComplexElementwiseDivisors
{
    MDiv2
        by[ComplexElementwisePlan::kMaxDims]; // the length of each mode; innermost: items in a line

    __host__ __device__ index_t divide(index_t n, int d) const
    {
        return static_cast<index_t>(by[d].div(static_cast<std::uint32_t>(n)));
    }
};
// The complex numbers the kernel loads and stores at once: 32 bytes, as two 16-byte loads.
template <typename R>
inline constexpr int kComplexElementwiseWidth = sizeof(R) == 4 ? 4 : 2;

// V complex numbers that are neighbours in memory.
template <typename C, int V>
struct alignas(16) ComplexPack
{
    C e[V];
};

// y0, y1 = op(x) for every complex number of the plan's tensor. op is called as
// op(y0, y1, x), like the operators of DeviceElementwise with one input and two outputs.
// V is what complex_elementwise_store_width allows; it divides the innermost length. WideLoad says
// that complex_elementwise_load_width allows V as well.
//
// DeviceElementwiseImpl can do the same step. This kernel is used because it pads nothing, so
// short modes cost no idle threads, and because it takes up to 12 modes. It only takes complex_t,
// one input, and outputs that share one layout.
//
// Neighbouring threads must take neighbouring numbers: the threads of a wave load and store
// together, and a cache line they share then moves once for all of them. So an item is one store,
// and not several stores that follow each other, although that would save divisions. For a line of
// 24 numbers with V = 4:
//
//   line      | 0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 .. 15 | 16 .. 19 | 20 .. 23 |
//   thread    | t          | t + 1      | t + 2      | t + 3    | t + 4    | t + 5    |
//
// Thread t of T takes the items t, t + T, t + 2T, ..., so a tensor of any size runs on a grid of
// any size. For each item the kernel finds
//   (1) its line and its first number in that line,
//   (2) where the line starts, from its index in every other mode, by division,
//   (3) and then loads, computes and stores its numbers.
template <typename R, typename Op, int V, bool WideLoad>
__global__ void
#if CK_USE_LAUNCH_BOUNDS
__launch_bounds__(CK_MAX_THREAD_PER_BLOCK, CK_MIN_BLOCK_PER_CU)
#endif
    kernel_complex_elementwise(const complex_t<R>* p_x,
                               complex_t<R>* p_y0,
                               complex_t<R>* p_y1,
                               const ComplexElementwisePlan plan,
                               const ComplexElementwiseDivisors divisors,
                               const Op op)
{
    using C                      = complex_t<R>;
    const int last               = plan.nd - 1; // the innermost mode
    const index_t items_per_line = plan.len[last] / V;
    const index_t num_items      = plan.total / V;
    const index_t num_threads    = static_cast<index_t>(gridDim.x * blockDim.x);
    const index_t first_item     = static_cast<index_t>(blockIdx.x * blockDim.x + threadIdx.x);
    for(index_t item = first_item; item < num_items; item += num_threads)
    {
        // (1) The line of this item, counted over all other modes, and the item's first
        //     number in it.
        index_t line        = divisors.divide(item, last);
        const index_t first = (item - line * items_per_line) * V;
        index_t x_offset    = first * plan.in[last];
        index_t y_offset    = first * plan.out[last];

        // (2) The index of the line in every other mode, innermost first. The outermost mode
        //     takes what is left, without a division.
        for(int d = last - 1; d > 0; --d)
        {
            const index_t rest  = divisors.divide(line, d);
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

        // (3) The load, compute, store.
        const C* x = p_x + x_offset;
        C* y0      = p_y0 + y_offset;
        C* y1      = p_y1 + y_offset;
        if constexpr(V == 1)
        {
            const C v = *x;
            op(*y0, *y1, v);
        }
        else
        {
            // Copies, not casts of the pointers: reading complex numbers through a pointer
            // to another type is undefined behaviour. The compiler makes the same 16-byte
            // loads and stores of them, because the two width functions have checked that
            // the pointers are aligned.
            constexpr std::size_t kAlign = alignof(ComplexPack<C, V>);
            ComplexPack<C, V> v, r0, r1;
            if constexpr(WideLoad)
            {
                __builtin_memcpy(&v, __builtin_assume_aligned(x, kAlign), sizeof(v));
            }
            else
            {
#pragma unroll
                for(int k = 0; k < V; ++k)
                {
                    v.e[k] = x[k * plan.in[last]];
                }
            }
            // An operator may take the V numbers of an item together.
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

} // namespace device
} // namespace tensor_operation
} // namespace ck
