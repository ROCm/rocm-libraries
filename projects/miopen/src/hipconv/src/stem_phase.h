#pragma once

// What every architecture's stem kernel shares: the layers it claims, its kernel arguments, and a
// dgrad as stride phases, each the stride-1 fprop over dy that computes one interleaved subgrid of
// dx.

#include "hipconv/conv_params.hpp"
#include "mathutil.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace hipconv::stem
{

struct StemPars
{
    int n, h, w, k, p, q, pad_h, pad_w;
};

// A dgrad's stride phase, its own kernel argument so that fprop's stays as small.
struct StemDgradPars : StemPars
{
    // Y's pixel, row and image steps in elements, which interleave the phase into dx.
    int ypx, yrow;
    int64_t yimg;
    // The view's filter tap (y, x) is the layer's (ky0 + kys y, kx0 + kxs x) of fkh × fkw, for
    // y < nky and x < nkx, with k and c exchanged.
    int fkh, fkw, ky0, kys, nky, kx0, kxs, nkx;
};

// Y's pixel, row and image steps, which for a dgrad phase are those of its pixels interleaved in
// dx.
inline __device__ int y_px(const StemPars& s)
{
    return s.k;
}
inline __device__ int y_px(const StemDgradPars& s)
{
    return s.ypx;
}
inline __device__ int y_row(const StemPars& s)
{
    return s.q * s.k;
}
inline __device__ int y_row(const StemDgradPars& s)
{
    return s.yrow;
}
inline __device__ int64_t y_img(const StemPars& s)
{
    return static_cast<int64_t>(s.p) * s.q * s.k;
}
inline __device__ int64_t y_img(const StemDgradPars& s)
{
    return s.yimg;
}

// Dgrad's output rows r, r + s, ... at stride s, along one dimension: the stride-1 fprop over dy
// with filter taps k0, k0 - s, ... of the layer's, nk of them.
struct PhaseDim
{
    int out, pad, k0, nk;
};

inline PhaseDim phase_dim(int in, int filter, int stride, int pad, int r)
{
    const int kr = (r + pad) % stride, nk = (filter - kr + stride - 1) / stride;
    const int d = (r + pad - kr) / stride;
    return {(in - r + stride - 1) / stride, nk - 1 - d, kr + stride * (nk - 1), nk};
}

// The smallest compiled filter that holds a phase's taps, or 0.
inline int view_filter(const ConvParams& par)
{
    int t = 0;
    for(int r = 0; r < par.stride_h; ++r)
        t = std::max(t, phase_dim(par.h, par.kh, par.stride_h, par.pad_h, r).nk);
    for(int r = 0; r < par.stride_w; ++r)
        t = std::max(t, phase_dim(par.w, par.kw, par.stride_w, par.pad_w, r).nk);
    return t <= 2 ? 2 : t <= 3 ? 3 : t <= 5 ? 5 : t <= 7 ? 7 : 0;
}

// A dgrad's stride phase (ry, rx) as the stride-1 fprop over dy that computes it: k and c, h and
// p, w and q trade places, and the filter is the phase's taps, flipped, padded with zeros to the
// view's size. Fprop is its own view.
inline ConvParams phase_view(const ConvParams& par, int ry = 0, int rx = 0)
{
    if(par.direction != Direction::Dgrad)
        return par;
    const PhaseDim y = phase_dim(par.h, par.kh, par.stride_h, par.pad_h, ry);
    const PhaseDim x = phase_dim(par.w, par.kw, par.stride_w, par.pad_w, rx);
    ConvParams v     = par;
    v.direction      = Direction::Fprop;
    v.h              = par.p;
    v.w              = par.q;
    v.p              = y.out;
    v.q              = x.out;
    v.c              = par.k;
    v.k              = par.c;
    v.kh = v.kw = view_filter(par);
    v.pad_h     = y.pad;
    v.pad_w     = x.pad;
    v.stride_h = v.stride_w = 1;
    return v;
}

// The layers every architecture's stem kernel claims. Dgrad runs as the fprop over dy, its k the
// view's channels, one launch per stride phase.
inline bool is_applicable(const ConvParams& layer)
{
    if(layer.input_type != DataType::fp16 && layer.input_type != DataType::bf16)
        return false;
    if(layer.weight_type != layer.input_type || layer.output_type != layer.input_type)
        return false;
    if(layer.order != TensorOrder::NHWC)
        return false;
    if(layer.direction == Direction::Dgrad)
    {
        // Fprop's filters and strides. Up to stride 2: each phase is a pass of the launch cost,
        // which holds four. Every phase's view padding is zero or more.
        if(layer.kh != layer.kw || (layer.kh != 3 && layer.kh != 5 && layer.kh != 7))
            return false;
        if(layer.stride_h != layer.stride_w || layer.stride_h > 2)
            return false;
        for(int r = 0; r < layer.stride_h; ++r)
            if(phase_dim(layer.h, layer.kh, layer.stride_h, layer.pad_h, r).pad < 0)
                return false;
        for(int r = 0; r < layer.stride_w; ++r)
            if(phase_dim(layer.w, layer.kw, layer.stride_w, layer.pad_w, r).pad < 0)
                return false;
    }
    else if(layer.direction != Direction::Fprop)
        return false;
    if(layer.groups != 1 || phase_view(layer).c >= 16)
        return false;
    return layer.dilation_h == 1 && layer.dilation_w == 1;
}

inline StemDgradPars stem_pars(const ConvParams& par, int ry = 0, int rx = 0)
{
    const ConvParams v = phase_view(par, ry, rx);
    StemDgradPars s{{v.n, v.h, v.w, v.k, v.p, v.q, v.pad_h, v.pad_w}};
    if(par.direction == Direction::Dgrad)
    {
        const PhaseDim y = phase_dim(par.h, par.kh, par.stride_h, par.pad_h, ry);
        const PhaseDim x = phase_dim(par.w, par.kw, par.stride_w, par.pad_w, rx);
        s.ypx            = par.stride_w * par.c;
        s.yrow           = par.stride_h * par.w * par.c;
        s.yimg           = static_cast<int64_t>(par.h) * par.w * par.c;
        s.fkh            = par.kh;
        s.fkw            = par.kw;
        s.ky0            = y.k0;
        s.kys            = -par.stride_h;
        s.nky            = y.nk;
        s.kx0            = x.k0;
        s.kxs            = -par.stride_w;
        s.nkx            = x.nk;
    }
    return s;
}

// Tiles across Q and P, and the full tiles among them.
struct TileGrid
{
    int64_t qt, pt, qf, pf;
};

template <typename Config>
TileGrid tile_grid(const Config& cfg, const ConvParams& par)
{
    return {divup(par.q, cfg.tw), divup(par.p, cfg.th), par.q / cfg.tw, par.p / cfg.th};
}

} // namespace hipconv::stem
