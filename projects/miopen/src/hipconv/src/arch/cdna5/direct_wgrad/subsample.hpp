#pragma once

#include "../direct/axis_phase.hpp"
#include "hipconv/conv_params.hpp"
#include "mathutil.h"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna5::direct_wgrad
{

// One spatial axis after subsampling the input by g = gcd(stride, dilation).
//
// For output index o and tap t, input index stride × o + dilation × t − pad equals
// g × (a.stride × o + a.dilation × t − a.pad) + a.in_off for the reduced Axis a. See
// docs/algorithms/details/direct/cdna5/direct-wgrad-stride.md.
struct Axis
{
    int stride   = 1; // stride / g
    int dilation = 1; // dilation / g
    int factor   = 1; // g
    int in_off   = 0; // first input index of the subsampled axis
    int in_size  = 0; // input size of the subsampled axis
    int pad      = 0; // padding of the subsampled axis
};

// Every input index the axis reads is congruent to -pad modulo g, so the reduced axis is the input
// subgrid of the axis decimated by g (direct::decimate_axis, see "Stride dividing the dilation" in
// docs/algorithms/details/direct/cdna5/direct-dilation.md): it starts at (-pad) mod g and has
// padding ceil(pad / g). Requires pad >= 0.
constexpr Axis reduce_axis(int stride, int dilation, int taps, int pad, int extent)
{
    // A one-tap axis reads no second tap, so its dilation is set to the stride: g = stride.
    if(taps == 1)
        dilation = stride;
    const int g                     = gcd(stride, dilation);
    const direct::DecimatedAxis dec = direct::decimate_axis(g, extent, pad);
    return {.stride   = stride / g,
            .dilation = dilation / g,
            .factor   = g,
            .in_off   = dec.grid.offset,
            .in_size  = dec.grid.size,
            .pad      = dec.pad};
}

// Output positions [begin, end) at which some filter tap t in [first, last] reads inside the input
// along axis a: 0 <= a.stride × o + a.dilation × t − a.pad < a.in_size and 0 <= o < out. The
// kernel, its reduction shape and the selector bound their rows and Q windows with it. Callers pass
// the last tap: given a tap count, the compiler reassociates the bound before it
// inlines the call and drops the no-overflow flags the kernel's code relies on.
struct TapRange
{
    int begin;
    int end;
    constexpr int size() const { return end - begin; }
};
constexpr TapRange tap_range(const Axis& a, int out, int first, int last)
{
    const int lead = a.pad - a.dilation * last;
    const int tail = a.in_size + a.pad - a.dilation * first;
    return {lead > 0 ? (lead - 1) / a.stride + 1 : 0,
            std::min(tail > 0 ? (tail - 1) / a.stride + 1 : tail, out)};
}

struct Axes
{
    Axis h, w;
};

inline Axes reduce_axes(const hipconv::ConvParams& par)
{
    return {reduce_axis(par.stride_h, par.dilation_h, par.kh, par.pad_h, par.h),
            reduce_axis(par.stride_w, par.dilation_w, par.kw, par.pad_w, par.w)};
}

} // namespace hipconv::cdna5::direct_wgrad
