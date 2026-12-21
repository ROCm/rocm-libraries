// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Derived from MIOpen's miopen_conv2d_depthwise_fwd.cpp (solvers ConvDirectDepthwiseFwd2D and
// ConvDirectDepthwiseFwd2DDilated).
//
// Depthwise (channels-per-group == 1) forward convolution over NCHW tensors.
//
// The generic grouped implicit-GEMM path degenerates for this problem class:
// with one channel per group GemmN == 1 and GemmK == Fy*Fx, so nearly the whole
// MFMA/WMMA tile is padding and the cost tracks the group count instead of the
// FLOPs. This kernel keeps the per-channel taps in registers and slides a
// register window down the input rows, so an input row shared by consecutive
// output rows is read once rather than FILTER_H times. When STRIDE_H is not a
// whole number of dilation steps no row is shared, and the window is reloaded
// per output row (see kRowsReusable).
//
// LANE_ON_DILATION_GRID selects the variant ConvDirectDepthwiseFwd2DDilated runs.
// With a dilated filter at stride 1, adjacent output rows (columns) read disjoint
// input rows (columns), so a lane walking adjacent outputs reloads its whole
// window for every output row. In this variant a lane walks outputs kRowStep
// rows and kColStep columns apart instead: the smallest step after which they
// read the same input rows (columns), which at stride 1 is the dilation. Each
// further output row then loads only kRowShift new rows, the outputs of a lane
// share window columns, and the window holds only the rows and columns on the
// dilation grid. With PAIR_COLUMNS the outputs of a lane stay adjacent along W
// and a window row holds the column of each (output, tap) pair instead; the
// solver uses it for 1xK filters, which have no rows to share.
//
// Compile-time parameters (one set per variant): IO_DTYPE, FILTER_H/W,
// PAD_H/W, STRIDE_H/W, DILATION_H/W, OUT_PER_LANE, ROW_CHUNK, WORKGROUP_SIZE,
// LANE_ON_DILATION_GRID, PAIR_COLUMNS, HAS_BIAS, HAS_ACT.
//
// HAS_BIAS adds bias[c] (one value per channel, IO_DTYPE) to every output before
// it is stored; the kernel then takes the bias pointer after `output`.
//
// HAS_ACT applies an activation to every output, after the bias, before it is
// stored; the kernel then takes the activation (ACT_* below), its three
// parameters and has_bias after oW. Built with HAS_BIAS; a graph without a bias
// passes has_bias 0, and the bias pointer is not read.

#ifndef IO_DTYPE
#define IO_DTYPE __half
#endif
#ifndef FILTER_H
#define FILTER_H 3
#endif
#ifndef FILTER_W
#define FILTER_W 3
#endif
#ifndef PAD_H
#define PAD_H 1
#endif
#ifndef PAD_W
#define PAD_W 1
#endif
#ifndef STRIDE_H
#define STRIDE_H 1
#endif
#ifndef STRIDE_W
#define STRIDE_W 1
#endif
#ifndef DILATION_H
#define DILATION_H 1
#endif
#ifndef DILATION_W
#define DILATION_W 1
#endif
#ifndef OUT_PER_LANE
#define OUT_PER_LANE 2
#endif
#ifndef ROW_CHUNK
#define ROW_CHUNK 8
#endif
#ifndef WORKGROUP_SIZE
#define WORKGROUP_SIZE 256
#endif
#ifndef LANE_ON_DILATION_GRID
#define LANE_ON_DILATION_GRID 0
#endif
#ifndef PAIR_COLUMNS
#define PAIR_COLUMNS 0
#endif
#ifndef HAS_BIAS
#define HAS_BIAS 0
#endif
#ifndef HAS_ACT
#define HAS_ACT 0
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace
{

constexpr int kFilterH = FILTER_H;
constexpr int kFilterW = FILTER_W;
constexpr int kPadH = PAD_H;
constexpr int kPadW = PAD_W;
constexpr int kStrideH = STRIDE_H;
constexpr int kStrideW = STRIDE_W;
constexpr int kDilationH = DILATION_H;
constexpr int kDilationW = DILATION_W;
constexpr int kOutPerLane = OUT_PER_LANE;
constexpr int kRowChunk = ROW_CHUNK;
constexpr int kWeightSize = kFilterH * kFilterW;

#if LANE_ON_DILATION_GRID

constexpr int Gcd(int a, int b)
{
    return b == 0 ? a : Gcd(b, a % b);
}

// Output rows a lane walks are kRowStep apart; between two of them the window
// moves by kRowShift rows, counted in dilation steps.
constexpr int kRowStep = kDilationH / Gcd(kStrideH, kDilationH);
constexpr int kRowShift = kRowStep * kStrideH / kDilationH;

// Output columns of a lane are kColStep apart. Window column s holds input
// column ColOffset(s) of the lane's span, and tap fw of output o reads window
// column ColSlot(o, fw).
#if PAIR_COLUMNS
constexpr int kColStep = 1;
constexpr int kColSlots = kOutPerLane * kFilterW;
constexpr int ColOffset(int s)
{
    return (s / kFilterW) * kStrideW + (s % kFilterW) * kDilationW;
}
constexpr int ColSlot(int o, int fw)
{
    return o * kFilterW + fw;
}
#else
constexpr int kColStep = kDilationW / Gcd(kStrideW, kDilationW);
constexpr int kColShift = kColStep * kStrideW / kDilationW;
constexpr int kColSlots = (kOutPerLane - 1) * kColShift + kFilterW;
constexpr int ColOffset(int s)
{
    return s * kDilationW;
}
constexpr int ColSlot(int o, int fw)
{
    return o * kColShift + fw;
}
#endif

// Input columns a lane's window spans.
constexpr int kSpanW = ColOffset(kColSlots - 1) + 1;

// Window rows form a ring of kFilterH slots keyed by row, in dilation steps from
// the first input row of the lane's first output row. The rows of one output
// are kFilterH consecutive keys, so the ring is collision-free.
constexpr int RowSlot(int j)
{
    return j % kFilterH;
}

#else

// Input columns a lane touches: its kOutPerLane outputs start kStrideW apart and
// each spans (kFilterW - 1) * kDilationW + 1 columns.
constexpr int kInSpanW = (kOutPerLane - 1) * kStrideW + (kFilterW - 1) * kDilationW + 1;

// Window slots, keyed by absolute input row modulo the row footprint of one
// output row. Rows within a footprint are kDilationH apart and span less than
// kWinSlots, so that mapping is collision-free.
constexpr int kWinSlots = (kFilterH - 1) * kDilationH + 1;

// A row of output row oh+1 is already resident iff it also belonged to output
// row oh, which needs kStrideH to be a whole number of dilation steps.
constexpr bool kRowsReusable = (kStrideH % kDilationH) == 0;
constexpr int kRowShift = kRowsReusable ? kStrideH / kDilationH : kFilterH;

#endif

__device__ inline float to_float(__half v)
{
    return __half2float(v);
}
__device__ inline float to_float(__hip_bfloat16 v)
{
    return __bfloat162float(v);
}
__device__ inline float to_float(float v)
{
    return v;
}

// The taps a lane keeps in registers for its whole tile, fp32 by default. The 1-D variant (one
// filter row, 31 taps) needs every register up to the 144-VGPR occupancy step, and the bias
// epilogue would push it over; its fp16 bias builds keep the taps as halves, widened inside the
// FMA (v_fma_mix), which stays under the step. Elsewhere the halves cost more instructions than
// the occupancy they gain.
template <typename T>
struct TapType
{
    using type = float;
};
#if HAS_BIAS && FILTER_H == 1
template <>
struct TapType<__half>
{
    using type = __half;
};
#endif
using tap_t = TapType<IO_DTYPE>::type;

__device__ inline tap_t to_tap(IO_DTYPE v)
{
    if constexpr(sizeof(tap_t) == sizeof(IO_DTYPE))
    {
        return v;
    }
    else
    {
        return to_float(v);
    }
}

__device__ inline void from_float(float v, __half& d)
{
    d = __float2half(v);
}
__device__ inline void from_float(float v, __hip_bfloat16& d)
{
    d = __float2bfloat16(v);
}
__device__ inline void from_float(float v, float& d)
{
    d = v;
}

} // namespace

#if HAS_ACT
// The activations, numbered as conv_rdna::ActivationMode.
#define ACT_RELU 0
#define ACT_SIGMOID 1
#define ACT_TANH 2
#define ACT_ELU 3
#define ACT_GELU 4
#define ACT_GELU_APPROX_TANH 5
#define ACT_SWISH 6
#define ACT_SOFTPLUS 7
#define ACT_IDENTITY 8

// The forward activations of hipDNN's pointwise reference, in fp32. `act` is a kernel argument,
// so every thread takes the same branch.
//   ACT_RELU      p0 lower clip, p1 upper clip, p2 slope below the lower clip
//   ACT_ELU       p0 alpha
//   ACT_SWISH     p0 beta
//   ACT_SOFTPLUS  p0 beta
// A call, not inlined: the store loops are unrolled so that the output tile is indexed by
// constants and stays in registers, and inlined there the switch would be copied once per
// output of the tile. In a loop that is not unrolled the tile moves to scratch; inlined into
// the unrolled loops the code grows several times, which on gfx1151 was slower than the call.
__device__ static __attribute__((noinline)) float
    activate(float v, int act, float p0, float p1, float p2)
{
    switch(act)
    {
    case ACT_RELU:
        return v <= p0 ? p2 * (v - p0) + p0 : (v >= p1 ? p1 : v);
    case ACT_SIGMOID:
        return 1.f / (1.f + expf(-v));
    case ACT_TANH:
        return tanhf(v);
    case ACT_ELU:
        return v > 0.f ? v : p0 * expm1f(v);
    case ACT_GELU:
        return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    case ACT_GELU_APPROX_TANH:
        return 0.5f * v * (1.f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    case ACT_SWISH:
        return v / (1.f + expf(-p0 * v));
    case ACT_SOFTPLUS:
    {
        // Linear above 20, where log1p(exp(s)) / beta equals v in fp32 and exp would overflow.
        const float s = p0 * v;
        return s > 20.f ? v : log1pf(expf(s)) / p0;
    }
    default:
        return v;
    }
}

// ReLU, the common case, inline; the other activations through the call above. `act` is a
// kernel argument, so the branch is uniform.
__device__ static inline float apply_activation(float v, int act, float p0, float p1, float p2)
{
    return act == ACT_RELU ? (v <= p0 ? p2 * (v - p0) + p0 : (v >= p1 ? p1 : v))
                           : activate(v, act, p0, p1, p2);
}
#endif

extern "C" __global__ void __launch_bounds__(WORKGROUP_SIZE)
    ConvFwdDepthwise2d(const IO_DTYPE* __restrict__ input, // [N, C, iH, iW]
                       const IO_DTYPE* __restrict__ weights, // [C, 1, FILTER_H, FILTER_W]
                       IO_DTYPE* __restrict__ output, // [N, C, oH, oW]
#if HAS_BIAS
                       const IO_DTYPE* __restrict__ bias, // [C]
#endif
                       int N,
                       int C,
                       int iH,
                       int iW,
                       int oH,
                       int oW
#if HAS_ACT
                       ,
                       int act,
                       float act_p0,
                       float act_p1,
                       float act_p2,
                       int has_bias
#endif
    )
{
#if LANE_ON_DILATION_GRID
    // Flat tile index over (n, c, row tile, column tile). A column tile covers
    // kOutPerLane * kColStep output columns, split into kColStep lanes whose
    // outputs interleave; a row tile likewise covers kRowChunk * kRowStep output
    // rows, split into kRowStep lanes.
    const int tiles_w = (oW + kOutPerLane * kColStep - 1) / (kOutPerLane * kColStep) * kColStep;
    const int row_tiles = (oH + kRowChunk * kRowStep - 1) / (kRowChunk * kRowStep) * kRowStep;
    const int per_image = tiles_w * row_tiles;
    // The tile count is a product of four tensor dimensions, and the solver's
    // AllTensorsLengthsFitIntoInt() check only bounds them individually, so the
    // product is carried in 64 bits. The derived indices below stay 32-bit.
    const long long total = static_cast<long long>(per_image) * N * C;
    const long long step = static_cast<long long>(gridDim.x) * WORKGROUP_SIZE;

    for(long long tile = static_cast<long long>(blockIdx.x) * WORKGROUP_SIZE + threadIdx.x;
        tile < total;
        tile += step)
    {
        const int nc = static_cast<int>(tile / per_image);
        const int t = static_cast<int>(tile - static_cast<long long>(nc) * per_image);
        const int c = nc % C;
        const int rt = t / tiles_w;
        const int ct = t - rt * tiles_w;
        const int ow0 = ct / kColStep * kOutPerLane * kColStep + ct % kColStep;
        const int oh0 = rt / kRowStep * kRowChunk * kRowStep + rt % kRowStep;
        const int iwb = ow0 * kStrideW - kPadW;

        tap_t taps[kFilterH][kFilterW];
        const IO_DTYPE* wptr = weights + static_cast<size_t>(c) * kWeightSize;
#if HAS_ACT
        const float bv = has_bias != 0 ? to_float(bias[c]) : 0.0f;
#elif HAS_BIAS
        const float bv = to_float(bias[c]);
#endif
#pragma unroll
        for(int fh = 0; fh < kFilterH; ++fh)
        {
#pragma unroll
            for(int fw = 0; fw < kFilterW; ++fw)
                taps[fh][fw] = to_tap(wptr[fh * kFilterW + fw]);
        }

        const size_t image_in = static_cast<size_t>(nc) * iH * iW;
        const size_t image_out = static_cast<size_t>(nc) * oH * oW;

        // The whole column span is interior, so the row loads need no
        // per-element bounds test. The stores below are guarded individually.
        const bool wide = (iwb >= 0) && (iwb + kSpanW <= iW);

        float win[kFilterH][kColSlots];

        auto load_row = [&](int slot, int ih) {
#pragma unroll
            for(int s = 0; s < kColSlots; ++s)
                win[slot][s] = 0.0f;
            if(ih < 0 || ih >= iH)
                return;
            const IO_DTYPE* row = input + image_in + static_cast<size_t>(ih) * iW;
            if(wide)
            {
#pragma unroll
                for(int s = 0; s < kColSlots; ++s)
                    win[slot][s] = to_float(row[iwb + ColOffset(s)]);
            }
            else
            {
#pragma unroll
                for(int s = 0; s < kColSlots; ++s)
                {
                    const int iw = iwb + ColOffset(s);
                    if(iw >= 0 && iw < iW)
                        win[slot][s] = to_float(row[iw]);
                }
            }
        };

        const int ih0 = oh0 * kStrideH - kPadH;
#pragma unroll
        for(int fh = 0; fh < kFilterH; ++fh)
            load_row(RowSlot(fh), ih0 + fh * kDilationH);

#pragma unroll
        for(int r = 0; r < kRowChunk; ++r)
        {
            const int oh = oh0 + r * kRowStep;
            if(oh >= oH)
                break;

            float acc[kOutPerLane];
#pragma unroll
            for(int o = 0; o < kOutPerLane; ++o)
                acc[o] = 0.0f;

            const int base = r * kRowShift;
#pragma unroll
            for(int fh = 0; fh < kFilterH; ++fh)
            {
                const int slot = RowSlot(base + fh);
#pragma unroll
                for(int o = 0; o < kOutPerLane; ++o)
                {
#pragma unroll
                    for(int fw = 0; fw < kFilterW; ++fw)
                        acc[o] = fmaf(to_float(taps[fh][fw]), win[slot][ColSlot(o, fw)], acc[o]);
                }
            }

            IO_DTYPE* out = output + image_out + static_cast<size_t>(oh) * oW + ow0;
#pragma unroll
            for(int o = 0; o < kOutPerLane; ++o)
            {
                if(ow0 + o * kColStep < oW)
                {
#if HAS_BIAS
                    acc[o] += bv;
#endif
#if HAS_ACT
                    acc[o] = apply_activation(acc[o], act, act_p0, act_p1, act_p2);
#endif
                    from_float(acc[o], out[o * kColStep]);
                }
            }

            // Fetch the rows the lane's next output row gains: filter row fh of
            // that row is row fh + kRowShift of this one, so only the last
            // kRowShift rows are new (all of them once kRowShift reaches
            // kFilterH). Skip it on the last row of the chunk and past the last
            // output row, where no iteration follows to read what was fetched.
            if(r + 1 < kRowChunk && oh + kRowStep < oH)
            {
                const int next = base + kRowShift;
#pragma unroll
                for(int fh = 0; fh < kFilterH; ++fh)
                {
                    if(fh < kFilterH - kRowShift)
                        continue;
                    load_row(RowSlot(next + fh), ih0 + (next + fh) * kDilationH);
                }
            }
        }
    }
#else
    // Flat tile index over (n, c, row-block, column-block). Flattening instead
    // of mapping (n, c) onto gridDim.y keeps workgroups full for the small
    // spatial sizes typical of the deeper layers of a detection network.
    const int tiles_w = (oW + kOutPerLane - 1) / kOutPerLane;
    const int row_tiles = (oH + kRowChunk - 1) / kRowChunk;
    const int per_image = tiles_w * row_tiles;
    // The tile count is a product of four tensor dimensions, and the solver's
    // AllTensorsLengthsFitIntoInt() check only bounds them individually, so the
    // product is carried in 64 bits. The derived indices below stay 32-bit.
    const long long total = static_cast<long long>(per_image) * N * C;
    const long long step = static_cast<long long>(gridDim.x) * WORKGROUP_SIZE;

    for(long long tile = static_cast<long long>(blockIdx.x) * WORKGROUP_SIZE + threadIdx.x;
        tile < total;
        tile += step)
    {
        const int nc = static_cast<int>(tile / per_image);
        const int t = static_cast<int>(tile - static_cast<long long>(nc) * per_image);
        const int c = nc % C;
        const int rt = t / tiles_w;
        const int ow0 = (t - rt * tiles_w) * kOutPerLane;
        const int oh0 = rt * kRowChunk;
        const int iwb = ow0 * kStrideW - kPadW;

        tap_t taps[kFilterH][kFilterW];
        const IO_DTYPE* wptr = weights + static_cast<size_t>(c) * kWeightSize;
#if HAS_ACT
        const float bv = has_bias != 0 ? to_float(bias[c]) : 0.0f;
#elif HAS_BIAS
        const float bv = to_float(bias[c]);
#endif
#pragma unroll
        for(int fh = 0; fh < kFilterH; ++fh)
        {
#pragma unroll
            for(int fw = 0; fw < kFilterW; ++fw)
                taps[fh][fw] = to_tap(wptr[fh * kFilterW + fw]);
        }

        const size_t image_in = static_cast<size_t>(nc) * iH * iW;
        const size_t image_out = static_cast<size_t>(nc) * oH * oW;

        // The whole column span is interior, so the row loads need no
        // per-element bounds test. This says nothing about the output columns:
        // the stores below are guarded individually, so a partial output tile
        // still takes the fast load path.
        const bool wide = (iwb >= 0) && (iwb + kInSpanW <= iW);

        float win[kWinSlots][kInSpanW];

        auto load_row = [&](int slot, int ih) {
#pragma unroll
            for(int s = 0; s < kInSpanW; ++s)
                win[slot][s] = 0.0f;
            if(ih < 0 || ih >= iH)
                return;
            const IO_DTYPE* row = input + image_in + static_cast<size_t>(ih) * iW;
            if(wide)
            {
#pragma unroll
                for(int s = 0; s < kInSpanW; ++s)
                    win[slot][s] = to_float(row[iwb + s]);
            }
            else
            {
#pragma unroll
                for(int s = 0; s < kInSpanW; ++s)
                {
                    const int iw = iwb + s;
                    if(iw >= 0 && iw < iW)
                        win[slot][s] = to_float(row[iw]);
                }
            }
        };

        // Slots are keyed by row offset relative to the row-block base, so both
        // the producer and the consumer index the window with constants.
        const int ih0 = oh0 * kStrideH - kPadH;
#pragma unroll
        for(int fh = 0; fh < kFilterH; ++fh)
            load_row((fh * kDilationH) % kWinSlots, ih0 + fh * kDilationH);

#pragma unroll
        for(int r = 0; r < kRowChunk; ++r)
        {
            const int oh = oh0 + r;
            if(oh >= oH)
                break;

            float acc[kOutPerLane];
#pragma unroll
            for(int o = 0; o < kOutPerLane; ++o)
                acc[o] = 0.0f;

            const int base = r * kStrideH;
#pragma unroll
            for(int fh = 0; fh < kFilterH; ++fh)
            {
                const int slot = (base + fh * kDilationH) % kWinSlots;
#pragma unroll
                for(int o = 0; o < kOutPerLane; ++o)
                {
#pragma unroll
                    for(int fw = 0; fw < kFilterW; ++fw)
                        acc[o] = fmaf(to_float(taps[fh][fw]),
                                      win[slot][o * kStrideW + fw * kDilationW],
                                      acc[o]);
                }
            }

            IO_DTYPE* out = output + image_out + static_cast<size_t>(oh) * oW + ow0;
#pragma unroll
            for(int o = 0; o < kOutPerLane; ++o)
            {
                if(ow0 + o < oW)
                {
#if HAS_BIAS
                    acc[o] += bv;
#endif
#if HAS_ACT
                    acc[o] = apply_activation(acc[o], act, act_p0, act_p1, act_p2);
#endif
                    from_float(acc[o], out[o]);
                }
            }

            // Fetch the rows the next output row gains. Row fh of that row is
            // already resident as row fh + kRowShift of this one when kStrideH
            // is a whole number of dilation steps; otherwise nothing survives
            // and the window is fully reloaded. Skip it on the last row of the
            // chunk and on the last output row, where no iteration follows to
            // read what was fetched.
            if(r + 1 < kRowChunk && oh + 1 < oH)
            {
                const int next = base + kStrideH;
#pragma unroll
                for(int fh = 0; fh < kFilterH; ++fh)
                {
                    if(kRowsReusable && fh < kFilterH - kRowShift)
                        continue;
                    load_row((next + fh * kDilationH) % kWinSlots, ih0 + next + fh * kDilationH);
                }
            }
        }
    }
#endif
}
