// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// The host part of the elementwise step over complex numbers: y0, y1 = op(x) for every number
// of a tensor, in any layout. With ComplexExpand as op it writes a complex tensor B as the rows
// of real 2 x 2 blocks, so that a complex contraction can run on a real contraction kernel.
//
// The parts, in the order a call goes through them:
//
//   ComplexExpand                    what is computed for one number of B: its two rows
//                                    (element/complex_element_wise_operation.hpp)
//   make_complex_elementwise_plan    where every number is read and written: the layout
//   launch_complex_elementwise       checks the plan, picks the load width and the grid
//   kernel_complex_elementwise       the loop over all numbers
//                                    (grid/gridwise_complex_elementwise.hpp)
//
// Words used in these files:
//
//   mode    one index of the tensor, with a length and a stride; strides count complex numbers
//   line    one pass along the innermost mode, with all other indices fixed
//   item    V numbers that follow each other in a line, taken by one thread; V is 1, 2 or 4
//   wide    one load or store of all V numbers of an item, when they are neighbours in memory

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ck/ck.hpp"
#include "ck/stream_config.hpp"
#include "ck/host_utility/kernel_launch.hpp"
#include "ck/utility/dtype_complex.hpp"
#include "ck/utility/magic_division.hpp"
#include "ck/tensor_operation/gpu/element/complex_element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/grid/gridwise_complex_elementwise.hpp"

namespace ck {
namespace tensor_operation {
namespace device {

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
inline bool make_complex_elementwise_plan(const std::vector<std::int64_t>& lengths,
                                          const std::vector<std::int64_t>& in_strides,
                                          const std::vector<std::int64_t>& out_strides,
                                          ComplexElementwisePlan& plan)
{
    struct Mode
    {
        std::int64_t len, in, out;
    };

    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    const std::int64_t max_total = kComplexElementwiseMaxTotal;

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

    ComplexElementwisePlan result;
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
    if(merged.size() > static_cast<std::size_t>(ComplexElementwisePlan::kMaxDims))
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

// Whether the kernel can run this plan: the list above ComplexElementwisePlan. A plan filled by
// hand that fails it would make the kernel write only a part of the output and report no error.
inline bool complex_elementwise_plan_is_runnable(const ComplexElementwisePlan& plan)
{
    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    if(plan.total < 0 || plan.nd < 1 || plan.nd > ComplexElementwisePlan::kMaxDims)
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
        if(count > kComplexElementwiseMaxTotal || in_span > max_index || out_span > max_index)
        {
            return false;
        }
    }
    return plan.total == 0 || plan.total == count;
}

// Whether a pack of V numbers may start at p.
template <typename R>
bool complex_elementwise_is_aligned(const complex_t<R>* p)
{
    constexpr std::size_t kAlign = alignof(ComplexPack<complex_t<R>, kComplexElementwiseWidth<R>>);
    return reinterpret_cast<std::uintptr_t>(p) % kAlign == 0;
}

// How many complex numbers the kernel can store at once for this plan and these outputs: the full
// width when the outputs are contiguous along the innermost mode, the full width divides its length
// and every other output stride, and both pointers are aligned to 16 bytes. Every store then starts
// at a multiple of the width and is aligned. Otherwise 1, which gives the same numbers and is only
// slower. Nothing is asked of the input: B is often transposed, its rows are always written packed.
template <typename R>
int complex_elementwise_store_width(const ComplexElementwisePlan& plan,
                                    const complex_t<R>* p_y0,
                                    const complex_t<R>* p_y1)
{
    constexpr int V = kComplexElementwiseWidth<R>;
    const int last  = plan.nd - 1;
    bool wide       = plan.out[last] == 1 && plan.len[last] % V == 0 &&
                complex_elementwise_is_aligned(p_y0) && complex_elementwise_is_aligned(p_y1);
    for(int d = 0; d < last; ++d)
    {
        wide = wide && plan.out[d] % V == 0;
    }
    return wide ? V : 1;
}

// How many complex numbers the kernel can load at once: the full width when it can store the full
// width and the same holds for the input. Otherwise 1.
template <typename R>
int complex_elementwise_load_width(const ComplexElementwisePlan& plan,
                                   const complex_t<R>* p_x,
                                   const complex_t<R>* p_y0,
                                   const complex_t<R>* p_y1)
{
    constexpr int V = kComplexElementwiseWidth<R>;
    const int last  = plan.nd - 1;
    bool wide = complex_elementwise_store_width(plan, p_y0, p_y1) == V && plan.in[last] == 1 &&
                complex_elementwise_is_aligned(p_x);
    for(int d = 0; d < last; ++d)
    {
        wide = wide && plan.in[d] % V == 0;
    }
    return wide ? V : 1;
}

// Starts y0, y1 = op(x) on stream_config.stream_id_ and returns without waiting for it, so the
// three buffers must stay allocated until the stream has run it. (With
// stream_config.time_kernel_ set it runs several times and waits, like every CK kernel.)
// p_x, p_y0 and p_y1 point to the first complex number of the input and of the two outputs;
// the outputs must not overlap each other or the input. The buffers must hold everything the
// plan reaches: the launch doesn't know their sizes.
//
// Throws std::runtime_error, before anything runs, for a plan that make_complex_elementwise_plan
// would not have filled and for a null pointer. A plan without elements does nothing.
//
// Returns what every CK launch returns, so that an operation with several kernels can add the
// times up: the average time of one run in milliseconds with time_kernel_ set, and 0 without.
template <typename R, typename Op>
float launch_complex_elementwise(const StreamConfig& stream_config,
                                 const ComplexElementwisePlan& plan,
                                 const complex_t<R>* p_x,
                                 complex_t<R>* p_y0,
                                 complex_t<R>* p_y1,
                                 const Op& op)
{
    if(!complex_elementwise_plan_is_runnable(plan))
    {
        throw std::runtime_error(
            "launch_complex_elementwise: the plan was not filled by make_complex_elementwise_plan");
    }
    if(plan.total == 0)
    {
        return 0;
    }
    // A null pointer would stop the program with a memory fault on the device.
    if(p_x == nullptr || p_y0 == nullptr || p_y1 == nullptr)
    {
        throw std::runtime_error("launch_complex_elementwise: a null pointer");
    }

    constexpr int V            = kComplexElementwiseWidth<R>;
    constexpr index_t kBlock   = CK_MAX_THREAD_PER_BLOCK;
    constexpr index_t kMaxGrid = 4096;
    static_assert(kMaxGrid * kBlock <= (index_t{1} << 20),
                  "kComplexElementwiseMaxTotal leaves room for one step of 2^20 threads");

    // The widest store and load the layout and the pointers allow: V or 1 each.
    const index_t width  = complex_elementwise_store_width(plan, p_y0, p_y1);
    const bool wide_load = complex_elementwise_load_width(plan, p_x, p_y0, p_y1) == V;

    // One thread for each work item, in up to kMaxGrid blocks; with more items than that,
    // every thread takes several.
    const index_t num_items = plan.total / width;
    ComplexElementwiseDivisors divisors;
    for(int d = 0; d < plan.nd; ++d)
    {
        const index_t length = d == plan.nd - 1 ? plan.len[d] / width : plan.len[d];
        divisors.by[d]       = MDiv2(static_cast<std::uint32_t>(length));
    }
    const dim3 grid(static_cast<unsigned>(std::min(kMaxGrid, (num_items + kBlock - 1) / kBlock)));
    const dim3 block(static_cast<unsigned>(kBlock));

    return launch_and_time_kernel(stream_config,
                                  wide_load    ? kernel_complex_elementwise<R, Op, V, true>
                                  : width == V ? kernel_complex_elementwise<R, Op, V, false>
                                               : kernel_complex_elementwise<R, Op, 1, false>,
                                  grid,
                                  block,
                                  0,
                                  p_x,
                                  p_y0,
                                  p_y1,
                                  plan,
                                  divisors,
                                  op);
}

} // namespace device

} // namespace tensor_operation
} // namespace ck
