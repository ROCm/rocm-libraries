#pragma once

// Host-side geometry of a config's output packing and of its operand loads.

#include "config.h"
#include "mathutil.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::direct_wgrad
{

// Output columns the machine would run under one packing.
//
// The column block's width depends on unfold_n alone, so the packing rule can cost the three
// packings without walking the table.
inline int packed_columns(const ConvParams& par, int unfold_n)
{
    const int w_unfold = MFMA_K / unfold_n;
    return divup(par.q, w_unfold) * w_unfold;
}

inline int packed_columns(const ConvParams& par, const Config& cfg)
{
    return packed_columns(par, cfg.unfold_n);
}

// One operand's channel run, in channels: the loader's contiguous run (window), the part of it the
// tile's waves_g groups use (kept), and the tensor's whole channel axis (total).
struct ChannelRun
{
    int window;
    int kept;
    int total;
};

// The run along S's C axis.
inline ChannelRun s_channel_run(const ConvParams& par, const Config& cfg)
{
    return {cfg.block_c(),
            minimum(cfg.block_c(), cfg.waves_g * par.channels_per_group()),
            par.groups * par.channels_per_group()};
}

// The run along dY's K axis.
inline ChannelRun dy_channel_run(const ConvParams& par, const Config& cfg)
{
    return {cfg.block_k(),
            minimum(cfg.block_k(), cfg.waves_g * par.filters_per_group()),
            par.groups * par.filters_per_group()};
}

} // namespace hipconv::cdna4::direct_wgrad
