// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedGeometry.hpp"

/// @file Conv3dGroupedNcdhwGeometry.hpp
/// The launch plan of the grouped 3x3x3 instances that read and write the graph's own NCDHW
/// tensors (rocke/library/builders/common/convolution_grouped_3d_ncdhw.py): rocKE's
/// conv_grouped_ncdhw.py for forward and dgrad, conv_grouped_ncdhw_wgrad.py for wgrad. This
/// header restates their instance ids, grids, integer arguments and problem rules. One launch
/// each; a wgrad instance with splits writes fp32 slabs, which ConvNchwTail folds into dW.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
{

/// One packaged instance, read off its instance_id.
struct NcdhwInstance
{
    Direction direction = Direction::FWD;
    int64_t cpg = 0; ///< Channels per group, C / G = K / G.
    int64_t stride = 0;
    // Forward and dgrad.
    std::array<int64_t, 3> tile{}; ///< Planes, rows and pixels of a workgroup.
    std::array<int64_t, 2> waves{}; ///< Over the pixels, over the output channels.
    int64_t parts = 0; ///< Workgroups per group, over the output channels.
    // Wgrad.
    int64_t runs = 0; ///< Runs of 8 pixels of the widest output row.
    int64_t rows = 0; ///< The most output rows.
    int64_t planes = 0; ///< Output planes of a K tile.
    int64_t wgradWaves = 0;
    int64_t splits = 0; ///< The slabs a launch wants, 0: fp16 dW in place.

    int64_t blockThreads() const
    {
        constexpr int64_t WAVE_SIZE = 64;
        return WAVE_SIZE * (direction == Direction::WGRAD ? wgradWaves : waves[0] * waves[1]);
    }
};

/// The instance @p id names; nullopt for an id of another family.
inline std::optional<NcdhwInstance> parseNcdhwInstance(std::string_view id)
{
    const auto eat = [&id](std::string_view token) {
        if(id.substr(0, token.size()) != token)
        {
            return false;
        }
        id.remove_prefix(token.size());
        return true;
    };
    const auto number = [&](std::string_view tag, int64_t& value, int64_t least = 1) {
        if(!eat(tag))
        {
            return false;
        }
        const auto [end, error] = std::from_chars(id.data(), id.data() + id.size(), value);
        id.remove_prefix(static_cast<size_t>(end - id.data()));
        return error == std::errc{} && value >= least && value <= conv_aot::MAX_BLOCK_THREADS;
    };
    NcdhwInstance s;
    if(!eat("conv3d_grp-"))
    {
        return std::nullopt;
    }
    if(eat("fwd-"))
    {
        s.direction = Direction::FWD;
    }
    else if(eat("dgrad-"))
    {
        s.direction = Direction::DGRAD;
    }
    else if(eat("wgrad-"))
    {
        s.direction = Direction::WGRAD;
    }
    else
    {
        return std::nullopt;
    }
    if(!eat("fp16") || !number("-c", s.cpg) || !number("-s", s.stride))
    {
        return std::nullopt;
    }
    const bool parsed = s.direction == Direction::WGRAD
                            ? number("-r", s.runs) && number("x", s.rows) && number("-p", s.planes)
                                  && number("-w", s.wgradWaves) && number("-sp", s.splits, 0)
                            : number("-t", s.tile[0]) && number("x", s.tile[1])
                                  && number("x", s.tile[2]) && number("-w", s.waves[0])
                                  && number("x", s.waves[1]) && number("-np", s.parts);
    return parsed && id.empty() && s.stride <= 2 && s.blockThreads() <= conv_aot::MAX_BLOCK_THREADS
               ? std::optional<NcdhwInstance>(s)
               : std::nullopt;
}

/// The names of the kernels' i32 arguments, after their three pointers.
constexpr std::array<std::string_view, 17> NCDHW_KERNARG_NAMES{"A_bytes",
                                                               "B_bytes",
                                                               "D_bytes",
                                                               "p_N",
                                                               "p_G",
                                                               "p_Da",
                                                               "p_Ha",
                                                               "p_Wa",
                                                               "p_Dd",
                                                               "p_Hd",
                                                               "p_Wd",
                                                               "p_nw",
                                                               "p_nw_mult",
                                                               "p_nw_shift",
                                                               "p_nd",
                                                               "p_nd_mult",
                                                               "p_nd_shift"};
constexpr std::array<std::string_view, 12> NCDHW_WGRAD_KERNARG_NAMES{"X_bytes",
                                                                     "Y_bytes",
                                                                     "W_bytes",
                                                                     "p_N",
                                                                     "p_G",
                                                                     "p_Di",
                                                                     "p_Hi",
                                                                     "p_Wi",
                                                                     "p_Do",
                                                                     "p_Ho",
                                                                     "p_Wo",
                                                                     "p_per"};

namespace detail
{

/// The forward or dgrad launch; the tensors' bytes are X, W, Y.
inline std::optional<Plan>
    ncdhwForwardPlan(const NcdhwInstance& s, const Match3d& m, const std::array<int64_t, 3>& bytes)
{
    const auto& p = m.problem;
    const bool dgrad = m.direction == Direction::DGRAD;
    const std::array<int64_t, 3> big{p.di, p.hi, p.wi};
    const std::array<int64_t, 3> small{p.dout, p.ho, p.wo};
    const auto& in = dgrad ? small : big;
    const auto& out = dgrad ? big : small;
    // The image the tiles walk: the output, or dY for a strided dgrad.
    const auto& image = dgrad && s.stride == 1 ? big : small;
    constexpr int64_t RUN = 4;
    if(small[2] < RUN)
    {
        return std::nullopt;
    }
    std::array<int64_t, 3> tiles{};
    for(size_t i = 0; i < tiles.size(); ++i)
    {
        tiles[i] = conv_aot::ceilDiv(image[i], s.tile[i]);
    }
    const auto columns = conv_aot::magicDivision(tiles[2]);
    const auto planes = conv_aot::magicDivision(tiles[0]);
    const std::array<int64_t, 3> grid{p.groups * s.parts, tiles[1] * tiles[2], p.n * tiles[0]};
    if(!columns || !planes || !conv_aot::gridFits(grid, s.blockThreads(), conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    auto args = i32Values({bytes[dgrad ? 2 : 0],
                           bytes[1],
                           bytes[dgrad ? 0 : 2],
                           p.n,
                           p.groups,
                           in[0],
                           in[1],
                           in[2],
                           out[0],
                           out[1],
                           out[2],
                           tiles[2],
                           columns->multiplier,
                           columns->shift,
                           tiles[0],
                           planes->multiplier,
                           planes->shift});
    if(!args)
    {
        return std::nullopt;
    }
    return Plan{{m.uids[dgrad ? 2 : 0], m.uids[1], m.uids[dgrad ? 0 : 2]},
                {bytes[dgrad ? 2 : 0], bytes[1], bytes[dgrad ? 0 : 2]},
                {s.blockThreads(), grid},
                std::move(*args),
                {},
                std::nullopt};
}

/// The wgrad launch; the tensors' bytes are X, W, Y.
inline std::optional<Plan>
    ncdhwWgradPlan(const NcdhwInstance& s, const Match3d& m, const std::array<int64_t, 3>& bytes)
{
    const auto& p = m.problem;
    constexpr int64_t RUN = 8;
    constexpr int64_t DEPTH_TAPS = 3; // One workgroup each.
    if(p.ho > s.rows || p.wo > RUN * s.runs)
    {
        return std::nullopt;
    }
    const auto planes = p.n * p.dout;
    const auto slab = bytes[1] / 2;
    const auto wanted
        = std::min({std::max(s.splits, int64_t{1}),
                    planes,
                    s.splits == 0 ? int64_t{1} : conv_nchw::TAIL_MAX_PARTIALS / slab});
    if(wanted < 1)
    {
        return std::nullopt;
    }
    const auto perSplit = conv_aot::ceilDiv(planes, wanted);
    const auto splits = conv_aot::ceilDiv(planes, perSplit); // Every split owns a plane.
    const auto dwBytes = s.splits == 0 ? bytes[1] : splits * slab * 4;
    const std::array<int64_t, 3> grid{p.groups * DEPTH_TAPS, splits, 1};
    auto args = i32Values({bytes[0],
                           bytes[2],
                           dwBytes,
                           p.n,
                           p.groups,
                           p.di,
                           p.hi,
                           p.wi,
                           p.dout,
                           p.ho,
                           p.wo,
                           perSplit});
    if(!args || !conv_aot::gridFits(grid, s.blockThreads(), conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    Plan plan{{m.uids[0], m.uids[2], m.uids[1]},
              {bytes[0], bytes[2], bytes[1]},
              {s.blockThreads(), grid},
              std::move(*args),
              {},
              std::nullopt};
    if(s.splits > 0)
    {
        plan.tail = conv_nchw::TailSource{
            splits, slab, std::numeric_limits<int32_t>::max(), 0, slab / p.k, false};
        // The slabs hold dW in the graph's own order: the tail folds them without a transpose.
        plan.staging.operands = {{2, false, {p.k, 1, slab / p.k}, 0, dwBytes}};
        plan.staging.workspaceBytes = dwBytes;
    }
    return plan;
}

} // namespace detail

/// The plan of @p s on @p m; nullopt when the instance does not serve it.
inline std::optional<Plan> makePlan(const NcdhwInstance& s, const Match3d& m)
{
    const auto& p = m.problem;
    if(!conv_aot::servesGrouped3d(m) || s.direction != m.direction || s.cpg * p.groups != p.c
       || s.stride != p.strideH)
    {
        return std::nullopt;
    }
    constexpr int64_t TAPS = 27;
    // The kernels keep 64 bytes of the i32 range above a tensor.
    constexpr int64_t BYTES_MAX = conv_aot::I32_MAX - 64;
    const auto x = detail::tensorBytes({p.n, p.c, p.di, p.hi, p.wi});
    const auto w = detail::tensorBytes({p.k, s.cpg, TAPS});
    const auto y = detail::tensorBytes({p.n, p.k, p.dout, p.ho, p.wo});
    if(!x || !w || !y || std::max({*x, *w, *y}) > BYTES_MAX)
    {
        return std::nullopt;
    }
    return m.direction == Direction::WGRAD ? detail::ncdhwWgradPlan(s, m, {*x, *w, *y})
                                           : detail::ncdhwForwardPlan(s, m, {*x, *w, *y});
}

/// The fallback rank of an instance that serves the graph, in (1, 3): above the instances that
/// copy the activations (planScore), and first the largest workgroup that still gives every
/// compute unit one.
inline double planScore(const NcdhwInstance& s, const Plan& plan)
{
    constexpr int64_t COMPUTE_UNITS = 256;
    const auto& grid = plan.conv.grid;
    const auto size = static_cast<double>(s.blockThreads())
                      / static_cast<double>(2 * conv_aot::MAX_BLOCK_THREADS);
    return grid[0] * grid[1] * grid[2] >= COMPUTE_UNITS ? 2.0 + size : 2.0 - size;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
