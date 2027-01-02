#pragma once

// The work any config must do on a layer: its FLOPs and the bytes of its operands and result.

#include "hipconv/conv_params.hpp"
#include "mathutil.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>

namespace hipconv
{

namespace layer_work_detail
{

// Bounds [lo, hi] of the outputs o whose tap t reads input o × stride + t × dilation - pad in
// [0, in).
inline std::pair<std::int64_t, std::int64_t>
live_outputs(int in, int out, int t, int pad, int stride, int dilation)
{
    const std::int64_t base = std::int64_t{t} * dilation - pad;
    return {std::max<std::int64_t>(0, -floor_div<std::int64_t>(base, stride)),
            std::min<std::int64_t>(out - 1, floor_div<std::int64_t>(in - 1 - base, stride))};
}

} // namespace layer_work_detail

// (output, tap) pairs along one axis whose input lies inside the tensor.
//
// Each tap's outputs with an input inside [0, in) form one interval, counted without visiting the
// outputs.
inline double live_pairs(int in, int out, int k, int pad, int stride, int dilation)
{
    double pairs = 0;
    for(int t = 0; t < k; ++t)
    {
        const auto [lo, hi] = layer_work_detail::live_outputs(in, out, t, pad, stride, dilation);
        pairs += static_cast<double>(std::max<std::int64_t>(0, hi - lo + 1));
    }
    return pairs;
}

// Inputs along one axis that some (output, tap) pair reads.
//
// Tap t reads every stride-th input of one interval. The inputs of taps t and
// t + stride / gcd(dilation, stride) have the same remainder mod stride, and among such taps the
// interval bounds increase with t, so their intervals merge in one pass.
inline double live_inputs(int in, int out, int k, int pad, int stride, int dilation)
{
    const int period = stride / std::gcd(dilation, stride);
    double inputs    = 0;
    for(int t0 = 0; t0 < std::min(period, k); ++t0)
    {
        std::int64_t first = 0;
        std::int64_t last  = -1;
        for(int t = t0; t < k; t += period)
        {
            const auto [lo, hi] =
                layer_work_detail::live_outputs(in, out, t, pad, stride, dilation);
            if(lo > hi)
                continue;
            const std::int64_t base = std::int64_t{t} * dilation - pad;
            const std::int64_t a    = lo * stride + base;
            const std::int64_t b    = hi * stride + base;
            if(last >= first && a <= last + stride)
            {
                last = std::max(last, b);
                continue;
            }
            if(last >= first)
                inputs += static_cast<double>((last - first) / stride + 1);
            first = a;
            last  = b;
        }
        if(last >= first)
            inputs += static_cast<double>((last - first) / stride + 1);
    }
    return inputs;
}

// (output, tap) pairs over the batch whose input lies inside the tensor.
inline double live_pair_count(const ConvParams& par)
{
    return static_cast<double>(par.n) *
           live_pairs(par.h, par.p, par.kh, par.pad_h, par.stride_h, par.dilation_h) *
           live_pairs(par.w, par.q, par.kw, par.pad_w, par.stride_w, par.dilation_w) *
           live_pairs(par.d, par.e, par.kd, par.pad_d, par.stride_d, par.dilation_d);
}

// FLOPs of the products whose input is not padding; the same in every direction.
inline double minimal_flops(const ConvParams& par)
{
    return 2.0 * par.n * par.k * par.channels_per_group() *
           live_pairs(par.h, par.p, par.kh, par.pad_h, par.stride_h, par.dilation_h) *
           live_pairs(par.w, par.q, par.kw, par.pad_w, par.stride_w, par.dilation_w) *
           live_pairs(par.d, par.e, par.kd, par.pad_d, par.stride_d, par.dilation_d);
}

// Bytes of the tensor the direction writes: Y, dX or dW.
inline double result_bytes(const ConvParams& par)
{
    const ConvSize s(par);
    switch(par.direction)
    {
    case Direction::Fprop:
        return static_cast<double>(s.output_bytes());
    case Direction::Dgrad:
        return static_cast<double>(s.input_grad_bytes());
    default:
        return static_cast<double>(s.weight_grad_bytes());
    }
}

// The bytes of the direction's two operands and its result, each counted once.
//
// Fprop and wgrad count only the inputs some (output, tap) pair reads; dgrad writes all of dX.
inline double compulsory_bytes(const ConvParams& par)
{
    const ConvSize s(par);
    const double read_input_bytes =
        static_cast<double>(par.n) * par.c *
        live_inputs(par.h, par.p, par.kh, par.pad_h, par.stride_h, par.dilation_h) *
        live_inputs(par.w, par.q, par.kw, par.pad_w, par.stride_w, par.dilation_w) *
        live_inputs(par.d, par.e, par.kd, par.pad_d, par.stride_d, par.dilation_d) *
        sizeof_data_type(par.input_type);
    switch(par.direction)
    {
    case Direction::Fprop:
        return read_input_bytes + double(s.weight_bytes()) + result_bytes(par);
    case Direction::Dgrad:
        return double(s.output_grad_bytes()) + double(s.weight_bytes()) + result_bytes(par);
    default:
        return read_input_bytes + double(s.output_grad_bytes()) + result_bytes(par);
    }
}

} // namespace hipconv
