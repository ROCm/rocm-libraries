#pragma once

// What grouped_pointwise and grouped_pointwise_wgrad share: the lane layout and the layers.

#include "hipconv/conv_params.hpp"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna4::pointwise_layout
{

// Channels a lane owns per pixel: one 16-byte load, which holds whole groups of every size served.
constexpr int VEC = 8;

// Threads per workgroup, laid out as (c / VEC) lanes across a pixel by the pixels that fit.
constexpr int BLOCK = 256;

inline int64_t pixels(const ConvParams& par)
{
    return static_cast<int64_t>(par.n) * par.e * par.p * par.q;
}

inline int slots(const ConvParams& par)
{
    return par.c / VEC;
}

inline int rows(const ConvParams& par)
{
    return std::max(1, BLOCK / slots(par));
}

// A grouped 1x1 at 2, 4 or 8 channels and as many filters per group, in fp16 or bf16 NHWC.
inline bool serves(const ConvParams& par)
{
    const bool ok_16bit = (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
                          par.weight_type == par.input_type && par.output_type == par.input_type;
    if(!ok_16bit || par.order != TensorOrder::NHWC)
        return false;
    const int cpg = par.channels_per_group();
    if(par.groups <= 1 || par.filters_per_group() != cpg)
        return false;
    if(cpg != 2 && cpg != 4 && cpg != 8)
        return false;
    if(par.kh != 1 || par.kw != 1 || par.kd != 1)
        return false;
    if(par.stride_h != 1 || par.stride_w != 1 || par.stride_d != 1)
        return false;
    if(par.pad_h != 0 || par.pad_w != 0 || par.pad_d != 0)
        return false;
    // A lane's 16-byte load holds whole groups, and a pixel's lanes fit one workgroup.
    if(par.c % VEC != 0 || par.c / VEC > BLOCK)
        return false;
    return par.n > 0;
}

} // namespace hipconv::cdna4::pointwise_layout
