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
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"

/// @file Conv3dGroupedGeometry.hpp
/// The launch plan of the 3-D grouped instances of the gfx950 conv AOT engines
/// (rocke/library/builders/common/convolution_grouped_3d.py): the instance's label, the
/// convolution's launch and the copies around it.
///
/// A forward or dgrad kernel reads NDHWC activations: the graph's NCDHW input and its filter
/// are copied into the workspace, and the output is copied back. The dgrad kernel is the
/// forward kernel of the transposed problem, dY its input. A wgrad kernel reads the NCDHW
/// tensors as they are and writes one fp32 [K, C/G, Z, Y, X] slab per split into the
/// workspace, which ConvNchwTail folds into dW.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
{

using conv_aot::Direction;
using conv_aot::Match3d;

/// A label's parts (PARTS in convolution_grouped_3d.py).
struct Instance
{
    Direction direction;
    int64_t cpg; ///< Channels per group, C / G = K / G.
    int64_t stride;
    int64_t blockGroups; ///< Groups per workgroup (forward, dgrad).
    int64_t blockCols; ///< Output columns per workgroup; a wgrad tile's.
    int64_t blockRows; ///< Output rows per workgroup, 0: every row; a wgrad tile's.
    int64_t splits; ///< The slabs a wgrad launch wants.
    int64_t threads; ///< Threads per workgroup.
};

/// The instance @p label names; nullopt for a label of another family.
inline std::optional<Instance> parseInstance(std::string_view label)
{
    constexpr std::string_view PREFIX = "grouped3d-";
    constexpr std::string_view FILTER = "-fp16-f3x3x3-p1x1x1";
    constexpr std::string_view SUFFIX = "-wave64-gfx950";
    const auto take = [&label](std::string_view text) {
        const bool found = label.substr(0, text.size()) == text;
        label.remove_prefix(found ? text.size() : 0);
        return found;
    };
    if(!take(PREFIX))
    {
        return std::nullopt;
    }
    Instance instance{};
    if(take("fwd"))
    {
        instance.direction = Direction::FWD;
    }
    else if(take("dgrad"))
    {
        instance.direction = Direction::DGRAD;
    }
    else if(take("wgrad"))
    {
        instance.direction = Direction::WGRAD;
    }
    else
    {
        return std::nullopt;
    }
    if(!take(FILTER))
    {
        return std::nullopt;
    }
    const auto number = [&](std::string_view name, int64_t& value) {
        if(!take(name))
        {
            return false;
        }
        const auto [end, error] = std::from_chars(label.data(), label.data() + label.size(), value);
        if(error != std::errc{} || value < 0)
        {
            return false;
        }
        label.remove_prefix(static_cast<size_t>(end - label.data()));
        return true;
    };
    if(!number("-cg", instance.cpg) || !number("-s", instance.stride)
       || !number("-bg", instance.blockGroups) || !number("-bq", instance.blockCols)
       || !number("-th", instance.blockRows) || !number("-sp", instance.splits)
       || !number("-t", instance.threads) || label != SUFFIX || instance.cpg < 1
       || instance.stride < 1 || instance.blockGroups < 1 || instance.blockCols < 1
       || instance.threads < 1
       || (instance.direction == Direction::WGRAD
           && (instance.splits < 1 || instance.blockRows < 1)))
    {
        return std::nullopt;
    }
    return instance;
}

/// The names of a wgrad kernel's i32 arguments, after its dY, X and dW pointers
/// (conv_direct_nchw_wgrad's grouped 3-D signature).
constexpr std::array<std::string_view, 18> WGRAD_KERNARG_NAMES{"dY_bytes",
                                                               "X_bytes",
                                                               "split",
                                                               "N",
                                                               "C",
                                                               "K",
                                                               "H",
                                                               "W",
                                                               "Ho",
                                                               "Wo",
                                                               "nwt_magic",
                                                               "nwt_shift",
                                                               "nht_magic",
                                                               "nht_shift",
                                                               "num_xcds",
                                                               "groups",
                                                               "Di",
                                                               "Do"};
/// The index of num_xcds among them.
constexpr size_t WGRAD_NUM_XCDS_ARG = 14;

/// The convolution's launch, as conv_aot::loadStepKernel reads it.
struct Step
{
    int64_t block;
    std::array<int64_t, 3> grid;
};

/// Everything an instance launches on a problem. The operand order is the kernel's: input,
/// filter, output for forward and dgrad (dgrad: dY, W, dX), dY, X, dW for wgrad.
struct Plan
{
    /// The graph tensors' uids and bytes in operand order.
    std::array<int64_t, 3> uids;
    std::array<int64_t, 3> bytes;
    Step conv;
    std::vector<int32_t> args;
    conv_nchw::Staging staging;
    /// The slabs of a wgrad plan's workspace, folded by ConvNchwTail.
    std::optional<conv_nchw::TailSource> tail;
};

namespace detail
{

inline std::optional<std::vector<int32_t>> i32Values(const std::vector<int64_t>& values)
{
    std::vector<int32_t> out;
    out.reserve(values.size());
    for(const auto value : values)
    {
        if(!conv_aot::fitsI32(value))
        {
            return std::nullopt;
        }
        out.push_back(static_cast<int32_t>(value));
    }
    return out;
}

/// The bytes of 16-bit elements over @p factors, when a kernel can address them.
inline std::optional<int64_t> tensorBytes(std::initializer_list<int64_t> factors)
{
    const auto elements = conv_aot::wideProduct(factors);
    if(!elements || *elements < 1 || *elements > std::numeric_limits<int32_t>::max() / 2)
    {
        return std::nullopt;
    }
    return *elements * 2;
}

} // namespace detail

/// The plan of a forward or dgrad @p instance on @p m, whose extents it fits.
inline std::optional<Plan> forwardPlan(const Instance& instance, const Match3d& m)
{
    const auto& p = m.problem;
    const bool dgrad = m.direction == Direction::DGRAD;
    // The kernel's own problem: its input and output activations [channels, D, H, W].
    const std::array<int64_t, 4> x{p.c, p.di, p.hi, p.wi};
    const std::array<int64_t, 4> y{p.k, p.dout, p.ho, p.wo};
    const auto& in = dgrad ? y : x;
    const auto& out = dgrad ? x : y;
    constexpr int64_t TAPS = 27;
    const auto inBytes = detail::tensorBytes({p.n, in[0], in[1], in[2], in[3]});
    const auto filterBytes = detail::tensorBytes({p.k, instance.cpg, TAPS});
    const auto outBytes = detail::tensorBytes({p.n, out[0], out[1], out[2], out[3]});
    if(!inBytes || !filterBytes || !outBytes || p.groups % instance.blockGroups != 0)
    {
        return std::nullopt;
    }
    const auto bands
        = instance.blockRows > 0 ? conv_aot::ceilDiv(out[2], instance.blockRows) : int64_t{1};
    auto args = detail::i32Values({*inBytes,
                                   *filterBytes,
                                   *outBytes,
                                   p.n,
                                   in[2],
                                   in[3],
                                   out[2],
                                   out[3],
                                   p.groups,
                                   in[0],
                                   out[0],
                                   in[2] * in[3] * in[0],
                                   in[3] * in[0],
                                   in[0],
                                   out[2] * out[3] * out[0],
                                   out[3] * out[0],
                                   out[0],
                                   in[1],
                                   out[1]});
    const std::array<int64_t, 3> grid{conv_aot::ceilDiv(out[3], instance.blockCols),
                                      p.groups / instance.blockGroups,
                                      p.n * out[1] * bands};
    if(!args || !conv_aot::fitsI32(grid[0] * instance.threads) || !conv_aot::fitsI32(grid[2]))
    {
        return std::nullopt;
    }
    Plan plan{{m.uids[dgrad ? 2 : 0], m.uids[1], m.uids[dgrad ? 0 : 2]},
              {*inBytes, *filterBytes, *outBytes},
              {instance.threads, grid},
              std::move(*args),
              {},
              std::nullopt};
    // The filter the kernel reads: [K][taps][C/G]; for dgrad [C][taps][K/G], which is each
    // group's [K/G][C/G * taps] matrix transposed.
    const auto filter = dgrad ? conv_nchw::Transpose{p.groups, instance.cpg, instance.cpg * TAPS}
                              : conv_nchw::Transpose{p.k, instance.cpg, TAPS};
    const auto filterOffset = conv_aot::alignStaging(*inBytes);
    const auto outOffset = conv_aot::alignStaging(filterOffset + *filterBytes);
    plan.staging.operands
        = {{0, true, {p.n, in[0], in[1] * in[2] * in[3]}, 0, *inBytes},
           {1, true, filter, filterOffset, *filterBytes},
           {2, false, {p.n, out[1] * out[2] * out[3], out[0]}, outOffset, *outBytes}};
    plan.staging.workspaceBytes = outOffset + *outBytes;
    return plan;
}

/// The plan of a wgrad @p instance on @p m, whose extents it fits.
inline std::optional<Plan> wgradPlan(const Instance& instance, const Match3d& m)
{
    const auto& p = m.problem;
    constexpr int64_t PLANES = 3; // The filter planes, one block each.
    constexpr int64_t SLAB_TAPS = 27;
    const auto dyBytes = detail::tensorBytes({p.n, p.k, p.dout, p.ho, p.wo});
    const auto xBytes = detail::tensorBytes({p.n, p.c, p.di, p.hi, p.wi});
    const auto dwBytes = detail::tensorBytes({p.k, instance.cpg, SLAB_TAPS});
    // The kernel's masked last column run is built for widths that need it.
    constexpr int64_t RUN = 8;
    if(!dyBytes || !xBytes || !dwBytes || (p.wi % RUN == 0 && p.wo % RUN == 0))
    {
        return std::nullopt;
    }
    const auto tilesH = conv_aot::ceilDiv(p.ho, instance.blockRows);
    const auto tilesW = conv_aot::ceilDiv(p.wo, instance.blockCols);
    const auto magicW = conv_aot::magicDivision(tilesW);
    const auto magicH = conv_aot::magicDivision(tilesH);
    const auto tiles = conv_aot::wideProduct({p.n, p.dout, tilesH, tilesW});
    const auto slab = *dwBytes / 2;
    const auto wanted
        = std::min({instance.splits, tiles.value_or(0), conv_nchw::TAIL_MAX_PARTIALS / slab});
    if(!magicW || !magicH || wanted < 1 || *tiles > (int64_t{1} << 30))
    {
        return std::nullopt;
    }
    // Every split owns at least one tile, so every slab is written.
    const auto splits = conv_aot::ceilDiv(*tiles, conv_aot::ceilDiv(*tiles, wanted));
    const auto blocks = p.groups * splits * PLANES;
    auto args = detail::i32Values({*dyBytes,
                                   *xBytes,
                                   splits,
                                   p.n,
                                   p.c,
                                   p.k,
                                   p.hi,
                                   p.wi,
                                   p.ho,
                                   p.wo,
                                   magicW->multiplier,
                                   magicW->shift,
                                   magicH->multiplier,
                                   magicH->shift,
                                   8,
                                   p.groups,
                                   p.di,
                                   p.dout});
    if(!args || !conv_aot::fitsI32(blocks * instance.threads))
    {
        return std::nullopt;
    }
    Plan plan{{m.uids[2], m.uids[0], m.uids[1]},
              {*dyBytes, *xBytes, *dwBytes},
              {instance.threads, {blocks, 1, 1}},
              std::move(*args),
              {},
              conv_nchw::TailSource{
                  splits, slab, std::numeric_limits<int32_t>::max(), 0, slab / p.k, false}};
    // The slabs hold dW in the graph's own order: the tail folds them without a transpose.
    plan.staging.operands = {{2, false, {p.k, 1, slab / p.k}, 0, splits * slab * 4}};
    plan.staging.workspaceBytes = splits * slab * 4;
    return plan;
}

/// The plan of @p instance on @p m, a problem conv_aot::servesGrouped3d takes; nullopt when
/// the instance is built for another direction, stride or channel count, or an extent
/// passes a kernel's i32 arguments.
inline std::optional<Plan> makePlan(const Instance& instance, const Match3d& m)
{
    const auto& p = m.problem;
    if(!conv_aot::servesGrouped3d(m) || instance.direction != m.direction
       || instance.cpg * p.groups != p.c || instance.stride != p.strideH)
    {
        return std::nullopt;
    }
    return m.direction == Direction::WGRAD ? wgradPlan(instance, m) : forwardPlan(instance, m);
}

/// The deterministic score of a served kernel, in (0, 1): fewer output rows per workgroup
/// first, which keeps every compute unit busy on a small image; past that the tuner decides.
inline double planScore(const Instance& instance)
{
    const auto rows = instance.blockRows > 0 ? instance.blockRows : int64_t{1024};
    return 1.0 / (1.0 + static_cast<double>(rows));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_grouped
