#pragma once

// CDNA4 grouped 1x1 convolution at 2, 4 or 8 channels and as many filters per group.
//
// An output element reads G inputs, so the layer is a stream over its tensors at under G FLOPs
// per byte: it runs on the VALU, fprop and dgrad as v_dot2 on packed pairs, with no LDS on the
// way, and is bound by HBM alone. Expanding W block-diagonally into a dense 1x1 GEMM reads the
// same bytes but stages them through LDS, and on MI355X ran 1.2-1.7x behind this; so did
// grouped_4c's 3x3 kernel compiled for 1x1.
//
// A lane owns VEC channels of a pixel, VEC / G whole groups, and holds their filters in
// registers, and computes pixels_per_lane pixels. grouped_pointwise_wgrad serves the weight
// gradient.

#include "config.hpp"
#include "config_desc.hpp"
#include "config_table.hpp"
#include "conv_kernel.h"
#include "launch_params.h"
#include "../pointwise_layout.h"
#include "bunnies.hpp"
#include "packed_ops.h"
#include "types.h"
#include "hipconv/conv_params.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cstdint>

namespace hipconv::cdna4::grouped_pointwise
{

using namespace pointwise_layout;

using bunnies::uint32x4;

// Fprop computes y[gG+i] = sum_j W[gG+i][j] x[gG+j]; dgrad dx[gG+j] = sum_i W[gG+i][j] dy[gG+i].
// Both sum over adjacent pairs of the reduction, which v_dot2 takes as they sit in a dword.
template <typename T, int G, Direction DIR, int PIX>
__global__ __launch_bounds__(BLOCK) void grouped_pointwise_cdna4(const T* __restrict__ in,
                                                                 const T* __restrict__ wei,
                                                                 T* __restrict__ out,
                                                                 int64_t num_pixels)
{
    constexpr int PAIRS = G / 2;
    using pair_t        = packed_vec_t<T, 2>;
    const int lanes     = static_cast<int>(blockDim.x);
    const int height    = static_cast<int>(blockDim.y);
    const int slot      = static_cast<int>(threadIdx.x);
    const int64_t pix0  = static_cast<int64_t>(blockIdx.x) * height * PIX + threadIdx.y;

    // W[k][j] for the lane's VEC filters: G loads of VEC, cached since every workgroup reads them.
    const uint32x4* const ws = reinterpret_cast<const uint32x4*>(wei) + G * slot;
    uint32_t wd[VEC * PAIRS];
#pragma unroll
    for(int l = 0; l < G; ++l)
    {
        const uint32x4 v = ws[l];
#pragma unroll
        for(int e = 0; e < 4; ++e)
            wd[l * 4 + e] = v[e];
    }
    // Pairs along the reduction: fprop's are W[o][2q], W[o][2q+1] as stored; dgrad's are
    // W[gG+2q][o], W[gG+2q+1][o], G elements apart, so they are packed once here.
    uint32_t wp[VEC * PAIRS];
    auto half = [&](int e) { return (wd[e / 2] >> (16 * (e % 2))) & 0xffffu; };
#pragma unroll
    for(int o = 0; o < VEC; ++o)
#pragma unroll
        for(int q = 0; q < PAIRS; ++q)
        {
            if constexpr(DIR == Direction::Fprop)
                wp[o * PAIRS + q] = wd[o * PAIRS + q];
            else
            {
                const int g = o / G, c = o % G;
                wp[o * PAIRS + q] =
                    half((g * G + 2 * q) * G + c) | (half((g * G + 2 * q + 1) * G + c) << 16);
            }
        }

    uint32x4 raw[PIX];
#pragma unroll
    for(int p = 0; p < PIX; ++p)
    {
        const int64_t pix = pix0 + p * height;
        raw[p]            = pix < num_pixels ? __builtin_nontemporal_load(
                                        reinterpret_cast<const uint32x4*>(in) + pix * lanes + slot)
                                             : uint32x4{};
    }
#pragma unroll
    for(int p = 0; p < PIX; ++p)
    {
        const int64_t pix = pix0 + p * height;
        // Copied out of the vector first: indexing raw[p] by (g * G) / 2 + q directly read the
        // wrong dword in a prototype built with ROCm 10.3's clang.
        uint32_t xd[VEC / 2];
#pragma unroll
        for(int e = 0; e < VEC / 2; ++e)
            xd[e] = raw[p][e];
        packed_vec_t<float, VEC> y;
#pragma unroll
        for(int o = 0; o < VEC; ++o)
        {
            const int g = o / G;
            float sum   = 0.0f;
#pragma unroll
            for(int q = 0; q < PAIRS; ++q)
                sum = packed_dot2<T>(std::bit_cast<pair_t>(wp[o * PAIRS + q]),
                                     std::bit_cast<pair_t>(xd[g * PAIRS + q]),
                                     sum);
            y[o] = sum;
        }
        if(pix < num_pixels)
            __builtin_nontemporal_store(std::bit_cast<uint32x4>(packed_convert<T>(y)),
                                        reinterpret_cast<uint32x4*>(out) + pix * lanes + slot);
    }
}

// One wave per workgroup, or the slots of a pixel when they are more: as a plain copy, 64-thread
// workgroups streamed 2-7% faster than 256-thread ones on MI355X, and this kernel up to 1.18x.
constexpr int FWD_THREADS = 64;

inline int fwd_rows(const ConvParams& par)
{
    return std::max(1, FWD_THREADS / slots(par));
}

inline int64_t fwd_workgroups(const Config& cfg, const ConvParams& par)
{
    const int64_t per = int64_t{fwd_rows(par)} * cfg.pixels_per_lane;
    return (pixels(par) + per - 1) / per;
}

inline LaunchParams get_launch_params(const Config& cfg, const ConvParams& par)
{
    LaunchParams lp;
    lp.block_size = dim3(slots(par), fwd_rows(par), 1);
    lp.grid       = dim3(static_cast<unsigned>(fwd_workgroups(cfg, par)), 1, 1);
    return lp;
}

// Each lane loads its group_size filters, VEC × group_size elements, and computes VEC outputs of
// group_size products for each of its pixels_per_lane pixels; pixels past the last are counted.
inline LaunchCost launch_cost(const Config& cfg, const ConvParams& par)
{
    const LaunchParams lp = get_launch_params(cfg, par);
    const unsigned block  = lp.block_size.x * lp.block_size.y;
    const double threads  = static_cast<double>(lp.grid.x) * block;
    const double elem     = static_cast<double>(sizeof_data_type(par.input_type));
    const double tensor   = static_cast<double>(pixels(par)) * par.c * elem;
    LaunchCost cost;
    cost.add({.kind          = "conv",
              .grid          = lp.grid.x,
              .block         = block,
              .tasks         = lp.grid.x,
              .other_flops   = threads * cfg.pixels_per_lane * VEC * cfg.group_size * 2.0,
              .bytes_read    = tensor + threads * cfg.group_size * VEC * elem,
              .bytes_written = tensor});
    return cost;
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& /*dev*/,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    auto typed = [&]<typename T>() {
        grouped_pointwise_cdna4<T, cfg.group_size, cfg.direction, cfg.pixels_per_lane>
            <<<lp.grid, lp.block_size, 0, stream>>>(static_cast<const T*>(in),
                                                    static_cast<const T*>(wei),
                                                    static_cast<T*>(out),
                                                    pixels(par));
    };
    if(par.input_type == DataType::bf16)
        typed.template operator()<bf16_t>();
    else
        typed.template operator()<fp16_t>();
}

class Grouped_Pointwise_ConvKernel : public ConvKernel
{
public:
    constexpr Grouped_Pointwise_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : ConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "grouped_pointwise";

    std::string_view name() const override { return FAMILY; }

    Algorithm algorithm() const override { return Algorithm::Grouped; }

    KVDescriptor config_descriptor() const override { return config_fields(cfg_); }

    bool supports_dims(int dims) const override { return dims == 2 || dims == 3; }

    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        return (par.direction == Direction::Fprop || par.direction == Direction::Dgrad) &&
               serves(par);
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        // HIP caps the work-items along X, grid.x * block.x, at 32 bits.
        return par.direction == cfg_.direction && par.channels_per_group() == cfg_.group_size &&
               fwd_workgroups(cfg_, par) * slots(par) <= UINT32_MAX;
    }

    LaunchParams get_launch_params(const Device& /*dev*/, const ConvParams& par) const override
    {
        return grouped_pointwise::get_launch_params(cfg_, par);
    }

    LaunchCost get_launch_cost(const Device& /*dev*/, const ConvParams& par) const override
    {
        return grouped_pointwise::launch_cost(cfg_, par);
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::grouped_pointwise
