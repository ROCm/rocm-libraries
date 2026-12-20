// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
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

    // The rows of V numbers, with the bits V calls of operator() give (the sign of a NaN may
    // differ), and one check for infinity and NaN instead of V. First every product in Kahan's
    // form, which is what operator* of complex_t returns when its result is finite. The sum of
    // all parts is infinite or NaN when any part is, so a finite sum says that operator* would
    // have returned these products. Otherwise all V are computed again with operator*; a sum of
    // finite parts that overflows only costs that second pass.
    template <int V>
    __host__ __device__ void
    Batch(complex_t<R>* row0, complex_t<R>* row1, const complex_t<R>* b) const
    {
        complex_t<R> t[V];
        R sum = R{0};
#pragma unroll
        for(int k = 0; k < V; ++k)
        {
            t[k] = complex_impl::kahan_multiply(alpha_, conj_b_ ? conj(b[k]) : b[k]);
            sum += t[k].real + t[k].imag;
        }
        if(!__builtin_isfinite(sum))
        {
#pragma unroll
            for(int k = 0; k < V; ++k)
            {
                t[k] = alpha_ * (conj_b_ ? conj(b[k]) : b[k]);
            }
        }
#pragma unroll
        for(int k = 0; k < V; ++k)
        {
            Rows(t[k], row0[k], row1[k]);
        }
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
// the smallest output stride. Fill it with make_complex_prepare_plan: the kernel relies on what
// that function checks. launch_complex_prepare refuses a plan the kernel can't run.
struct ComplexPreparePlan
{
    static constexpr int kMaxDims = 12;

    int nd                = 1;
    index_t len[kMaxDims] = {1};
    index_t in[kMaxDims]  = {1};
    index_t out[kMaxDims] = {1};
    index_t total         = 1; // number of complex numbers
};

// The most complex numbers a plan holds. The kernel's loop counter goes up to the number of
// elements plus one step of at most 2^20, so the number stays 2^21 below the largest index_t.
inline constexpr std::int64_t kComplexPrepareMaxTotal =
    std::int64_t{std::numeric_limits<index_t>::max()} - (std::int64_t{1} << 21);

// Fills the plan from the modes of a tensor, given in any order. Modes of length 1 are dropped,
// and two modes become one when the outer one continues the inner one in the input and in the
// output, so a tensor that is contiguous in both is a single mode.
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
            // Two threads would write one place: the modes inside q reach its next step.
            if(q.out < x.out * x.len)
            {
                return false;
            }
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
// Every group of numbers then starts at a multiple of the width and is aligned. Otherwise 1.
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
//
// A plain loop: a work item is a run of `run` loads of V neighbours along the innermost mode.
// Its place in the other modes is found once, by division (the outermost mode needs none);
// inside the run only the pointers move. A thread takes every (number of threads)-th work
// item, so a tensor of any size runs on a grid of any size. V is 1, or what
// complex_prepare_load_width allows.
//
// Why this kernel exists next to DeviceElementwiseImpl
//
// The expansion can also run on DeviceElementwiseImpl: it takes one complex input and two
// outputs and gives the same numbers. Both were measured, and this kernel was chosen for speed.
//
// Executed instructions per 32 complex elements, counted with the prototype of this kernel in
// the rocJitsu emulator (gfx1251, N = K = 256; DeviceElementwiseImpl with the same merged
// modes):
//
//                                            this kernel      DeviceElementwiseImpl
//                                            cf32    cf64     cf32     cf64
//   B contiguous in input and output         24.6    54.5     67.8     72.3
//   one number per load (column-major B)     55.5    64.0     70.0     74.7
//   12 modes in scattered order              366     376      4,310    4,552
//
// Where the difference comes from:
//   - This kernel finds the place of a run of loads once and then only moves pointers.
//     DeviceElementwiseImpl does the division for each element.
//   - This kernel reads and writes through plain pointers, 16 bytes at a time when the plan
//     and the pointers allow it. DeviceElementwiseImpl checks for each access whether the
//     element is inside the tensor and writes through buffer resources.
//
// What the numbers don't show:
//   - They are instruction counts from an emulator, not times.
//   - For a plain transpose both kernels are equal (about 32 instructions per 32 elements):
//     there every load is one number, and the division is the same work.
//
// What this kernel can't do: it only takes complex_t, one input, and outputs that share one
// layout. For anything else use DeviceElementwiseImpl.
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
    using C                  = complex_t<R>;
    const int nd             = plan.nd;
    const index_t inner_runs = plan.len[nd - 1] / (V * run);
    const index_t num_runs   = plan.total / (V * run);
    const index_t x_stride   = plan.in[nd - 1] * V;
    const index_t y_stride   = plan.out[nd - 1] * V;
    const index_t step       = static_cast<index_t>(gridDim.x * blockDim.x);
    for(index_t c = static_cast<index_t>(blockIdx.x * blockDim.x + threadIdx.x); c < num_runs;
        c += step)
    {
        index_t outer       = c / inner_runs;
        const index_t inner = (c - outer * inner_runs) * run * V;
        index_t x_offset    = inner * plan.in[nd - 1];
        index_t y_offset    = inner * plan.out[nd - 1];
        for(int d = nd - 2; d > 0; --d)
        {
            const index_t q = outer / plan.len[d];
            const index_t r = outer - q * plan.len[d];
            x_offset += r * plan.in[d];
            y_offset += r * plan.out[d];
            outer = q;
        }
        if(nd >= 2)
        {
            x_offset += outer * plan.in[0];
            y_offset += outer * plan.out[0];
        }
        const C* x = p_x + x_offset;
        C* y0      = p_y0 + y_offset;
        C* y1      = p_y1 + y_offset;
        for(index_t u = 0; u < run; ++u, x += x_stride, y0 += y_stride, y1 += y_stride)
        {
            if constexpr(V == 1)
            {
                const C v = *x;
                op(*y0, *y1, v);
            }
            else
            {
                const ComplexPack<C, V> v = *reinterpret_cast<const ComplexPack<C, V>*>(x);
                ComplexPack<C, V> r0, r1;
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
                *reinterpret_cast<ComplexPack<C, V>*>(y0) = r0;
                *reinterpret_cast<ComplexPack<C, V>*>(y1) = r1;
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
    // The kernel checks nothing itself: with a plan filled by hand it writes only a part of the
    // output and reports no error, and a null pointer stops the program with a memory fault.
    const std::int64_t max_index = std::numeric_limits<index_t>::max();
    std::int64_t count = 1, in_span = 0, out_span = 0;
    bool valid = plan.total >= 0 && plan.nd >= 1 && plan.nd <= ComplexPreparePlan::kMaxDims;
    for(int d = 0; valid && d < plan.nd; ++d)
    {
        valid = plan.len[d] >= 1 && plan.in[d] >= 1 && plan.out[d] >= 1;
        count *= plan.len[d];
        in_span += std::int64_t{plan.len[d] - 1} * plan.in[d];
        out_span += std::int64_t{plan.len[d] - 1} * plan.out[d];
        valid = valid && count <= kComplexPrepareMaxTotal && in_span <= max_index &&
                out_span <= max_index;
    }
    if(!valid || (plan.total != 0 && plan.total != count))
    {
        throw std::runtime_error(
            "launch_complex_prepare: the plan was not filled by make_complex_prepare_plan");
    }
    if(plan.total == 0)
    {
        return;
    }
    if(p_x == nullptr || p_y0 == nullptr || p_y1 == nullptr)
    {
        throw std::runtime_error("launch_complex_prepare: a null pointer");
    }
    // Up to 8 loads per work item: the longest run that divides the loads of the innermost mode.
    constexpr int V            = kComplexPrepareWidth<R>;
    const index_t width        = complex_prepare_load_width(plan, p_x, p_y0, p_y1);
    constexpr index_t kMaxRun  = 8;
    constexpr index_t kBlock   = CK_MAX_THREAD_PER_BLOCK;
    constexpr index_t kMaxGrid = 4096; // the plan relies on kMaxGrid * kBlock <= 2^20
    index_t run                = kMaxRun;
    while(plan.len[plan.nd - 1] / width % run != 0)
    {
        run /= 2;
    }
    const index_t work = plan.total / (width * run);
    const dim3 grid(static_cast<unsigned>(std::min(kMaxGrid, (work + kBlock - 1) / kBlock)));
    const dim3 block(static_cast<unsigned>(kBlock));
    if(width == V)
    {
        launch_and_time_kernel(stream_config,
                               kernel_complex_prepare<R, Op, V>,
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
    else
    {
        launch_and_time_kernel(stream_config,
                               kernel_complex_prepare<R, Op, 1>,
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
}

} // namespace device

} // namespace tensor_operation
} // namespace ck
