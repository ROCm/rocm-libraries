// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file Conv3dDenseGeometry.hpp
/// The launch plan of the 3-D dense forward and backward-data instances of
/// hipkernel:Gfx950ConvFwdAot and hipkernel:Gfx950ConvDgradAot
/// (rocke/library/builders/common/convolution_dense_3d.py): it restates rr3d_reason and the
/// launch geometries of rocKE's conv_direct3d_rr_mfma.py. Pure functions of the problem and
/// the instance's label. A backward-data problem runs as the forward convolution of dY with
/// padding 2 and the flipped, channel-swapped filter.
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense
{

inline constexpr std::string_view LABEL_PREFIX
    = "conv3d-direct3d_rr_mfma-bf16-3d-f3x3x3-p0x0x0-s1x1x1-d1x1x1-g1-";
inline constexpr std::string_view LABEL_SUFFIX = "-wave64-gfx950-llvm24";
inline constexpr const char* STACK_LAUNCH = "stack";
inline constexpr const char* FMT_LAUNCH = "fmt";
inline constexpr const char* CONV_LAUNCH = "conv";
inline constexpr const char* FOLD_LAUNCH = "fold";
/// STACK_CHANNELS of convolution_dense_3d.py.
inline constexpr int64_t STACK_CHANNELS = 16;

/// An instance: its direction and the knobs of Rr3dSpec.
struct Instance
{
    conv_aot::Direction direction = conv_aot::Direction::FWD;
    int64_t kw16 = 0;
    int64_t wp = 0;
    int64_t split = 1;
    bool k4w = false;
    bool chunk = false;
    bool c32 = false;
    bool kSmall = false;
    bool k1w = false;
    bool zs = false;

    int64_t tileK() const
    {
        return 16 * kw16 * (k4w ? 4 : k1w ? 1 : 2);
    }

    int64_t tileRows() const
    {
        return wp * (k4w ? 1 : k1w ? 4 : 2);
    }
};

/// The instance @p label names, or nullopt for any other label.
inline std::optional<Instance> parseInstance(std::string_view label)
{
    if(label.size() <= LABEL_PREFIX.size() + LABEL_SUFFIX.size()
       || label.substr(0, LABEL_PREFIX.size()) != LABEL_PREFIX
       || label.substr(label.size() - LABEL_SUFFIX.size()) != LABEL_SUFFIX)
    {
        return std::nullopt;
    }
    label.remove_prefix(LABEL_PREFIX.size());
    label.remove_suffix(LABEL_SUFFIX.size());
    Instance instance;
    const auto next = [&label] {
        const auto end = label.find('-');
        const auto part = label.substr(0, end);
        label = end == std::string_view::npos ? std::string_view{} : label.substr(end + 1);
        return part;
    };
    const auto direction = next();
    if(direction == "dgrad")
    {
        instance.direction = conv_aot::Direction::DGRAD;
    }
    else if(direction != "fwd")
    {
        return std::nullopt;
    }
    while(!label.empty())
    {
        const auto part = next();
        const auto equals = part.find('=');
        if(equals == std::string_view::npos)
        {
            return std::nullopt;
        }
        const auto name = part.substr(0, equals);
        const auto text = part.substr(equals + 1);
        bool* flag = name == "k4w"       ? &instance.k4w
                     : name == "chunk"   ? &instance.chunk
                     : name == "c32"     ? &instance.c32
                     : name == "k_small" ? &instance.kSmall
                     : name == "k1w"     ? &instance.k1w
                     : name == "zs"      ? &instance.zs
                                         : nullptr;
        int64_t* number = name == "kw16"    ? &instance.kw16
                          : name == "wp"    ? &instance.wp
                          : name == "split" ? &instance.split
                                            : nullptr;
        if(flag != nullptr && text == "true")
        {
            *flag = true;
            continue;
        }
        const auto* const last = text.data() + text.size();
        if(number == nullptr)
        {
            return std::nullopt;
        }
        const auto parsed = std::from_chars(text.data(), last, *number);
        if(parsed.ec != std::errc{} || parsed.ptr != last)
        {
            return std::nullopt;
        }
    }
    // The shapes rr3d_reason admits whatever the problem.
    const bool tile
        = instance.kSmall ? instance.kw16 == 1 : instance.kw16 == 2 || instance.kw16 == 3;
    const bool rows
        = instance.wp >= 4 && instance.wp <= (instance.kw16 == 3 ? 8 : 11)
          && !(instance.kw16 == 3 && instance.wp == 8 && (instance.chunk || !instance.k4w));
    const bool stacked = !instance.zs || (!instance.c32 && instance.split == 1);
    const bool waves = !instance.k1w || (instance.kSmall && !instance.k4w);
    return tile && rows && stacked && waves && instance.split >= 1
               ? std::optional<Instance>(instance)
               : std::nullopt;
}

/// One launch: its grid in workgroups, its workgroup's x extent and its i32 kernargs, in
/// kernarg order.
struct Launch
{
    std::array<int64_t, 3> grid;
    int64_t block;
    std::vector<int32_t> args;
};

/// The launches of one instance on one problem, in the order stack, fmt, conv, fold.
struct Plan
{
    std::optional<Launch> stack;
    Launch fmt;
    Launch conv;
    std::optional<Launch> fold;
    /// The workspace: the formatted filter at 0, then the stacked input or the partials.
    int64_t secondOffset;
    int64_t workspaceBytes;
    /// The input (X, or dY), the filter and the output (Y, or dX).
    std::array<int64_t, 3> graphBytes;
    /// A static cost, about microseconds, for the fallback score.
    double cost;
};

/// The kernarg names of each launch after its pointers: rr3d_zstack_arg_names,
/// rr3d_wfmt_arg_names and rr3d_arg_names; the fold takes the forward direct block
/// (conv_aot::DIRECT_KERNARG_NAMES).
inline constexpr std::array<std::string_view, 8> STACK_KERNARG_NAMES{
    "A_bytes", "D_bytes", "p_N", "p_Di", "p_Do", "p_Hi", "p_Wi", "p_total_c"};
inline constexpr std::array<std::string_view, 4> FMT_KERNARG_NAMES{
    "A_bytes", "D_bytes", "p_total_c", "p_total_k"};
inline constexpr std::array<std::string_view, 12> CONV_KERNARG_NAMES{"A_bytes",
                                                                     "B_bytes",
                                                                     "D_bytes",
                                                                     "p_N",
                                                                     "p_Di",
                                                                     "p_Hi",
                                                                     "p_Wi",
                                                                     "p_Do",
                                                                     "p_Ho",
                                                                     "p_Wo",
                                                                     "p_total_c",
                                                                     "p_total_k"};

/// Whether @p instance's staged tile fits an LDS buffer (_lds_bytes of
/// conv_direct3d_rr_mfma.py).
inline bool ldsFits(const Instance& instance)
{
    constexpr int64_t BUFFER = 80 * 1024;
    constexpr int64_t PIXEL = 128;
    const auto rows = instance.tileRows() + 2;
    const auto columns = instance.chunk ? 40 : 34;
    const auto main = conv_aot::ceilDiv(rows, 2);
    const auto side = conv_aot::ceilDiv(rows, 8);
    const auto pad
        = (2 * main > rows ? 4096 : 0) + (8 * side - rows) * (instance.chunk ? 1024 : 256);
    return rows * columns * PIXEL + pad <= BUFFER;
}

/// The plan of @p instance on @p p (conv_aot::servesDense3d's problems), or nullopt when it
/// does not serve it.
inline std::optional<Plan> makePlan(const Instance& instance, const conv_aot::Problem3d& p)
{
    using conv_aot::boundedProduct;
    using conv_aot::ceilDiv;
    constexpr int64_t HALF = 32; // channels of half a chunk
    constexpr int64_t MAX_GRID = 256;
    constexpr int64_t CONV_BLOCK = 512;
    constexpr int64_t BLOCK = 256;
    // 16-byte granules per lane of Rr3dWfmtSpec.
    const int64_t fmtPer = instance.zs ? 1 : 4;
    constexpr int64_t ALIGNMENT = 256;
    const bool dgrad = instance.direction == conv_aot::Direction::DGRAD;
    // The forward-equivalent problem.
    const auto inC = dgrad ? p.k : p.c;
    const auto outK = dgrad ? p.c : p.k;
    const auto di = dgrad ? p.dout : p.di;
    const auto hi = dgrad ? p.ho : p.hi;
    const auto wi = dgrad ? p.wo : p.wi;
    const auto dout = dgrad ? p.di : p.dout;
    const auto ho = dgrad ? p.hi : p.ho;
    const auto wo = dgrad ? p.wi : p.wo;
    const auto tileK = instance.tileK();
    // A small K is masked by element, but the partials' four-channel stores need all 16.
    const bool channels = !instance.kSmall     ? outK % tileK == 0
                          : instance.split > 1 ? outK == 16
                                               : outK <= 16;
    if(!ldsFits(instance) || !channels)
    {
        return std::nullopt;
    }
    const auto halves = instance.zs ? 1 : ceilDiv(inC, HALF);
    if(instance.zs ? ceilDiv(3 * inC, 8) * 8 != STACK_CHANNELS
                   : inC % HALF != 0 || (halves % 2 == 1) != instance.c32)
    {
        return std::nullopt;
    }
    // Every piece of a split keeps two chunks of the plane with the fewest depth taps.
    if(!instance.zs && ceilDiv((dgrad ? 1 : 3) * halves, 2) / instance.split < 2)
    {
        return std::nullopt;
    }
    const auto chunks = ceilDiv((instance.zs ? 1 : 3) * halves, 2);
    const auto inBytes = boundedProduct({p.n, di, hi, wi, inC, 2});
    const auto outBytes = boundedProduct({p.n, dout, ho, wo, outK, 2});
    const auto filterBytes = boundedProduct({inC, 27, outK, 2});
    const auto fmtBytes = boundedProduct({ceilDiv(outK, tileK) * tileK, 9, chunks, 2 * HALF, 2});
    const auto stackBytes = instance.zs ? boundedProduct({p.n, dout, hi, wi, STACK_CHANNELS, 2})
                                        : std::optional<int64_t>(0);
    const auto partialBytes = instance.split > 1
                                  ? boundedProduct({instance.split, p.n, dout, ho, wo, outK, 4})
                                  : std::optional<int64_t>(0);
    if(!inBytes || !outBytes || !filterBytes || !fmtBytes || !stackBytes || !partialBytes)
    {
        return std::nullopt;
    }
    const bool wholePlanes = !dgrad || instance.zs;
    const auto packs = p.n * (wholePlanes ? dout : 1);
    const auto columns
        = instance.chunk ? ceilDiv(packs * ceilDiv(wo, 8), 4) : packs * ceilDiv(wo, HALF);
    const auto items = boundedProduct({wholePlanes ? 1 : dout,
                                       columns,
                                       ceilDiv(ho, instance.tileRows()),
                                       ceilDiv(outK, tileK),
                                       instance.split});
    if(!items)
    {
        return std::nullopt;
    }
    // Every value below divides a byte count bounded above.
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    Plan plan{};
    plan.graphBytes = {*inBytes, *filterBytes, *outBytes};
    plan.fmt = {{ceilDiv(*fmtBytes / 16, BLOCK * fmtPer), 1, 1},
                BLOCK,
                {i32(*filterBytes), i32(*fmtBytes), i32(inC), i32(outK)}};
    if(instance.zs)
    {
        plan.stack = Launch{{ceilDiv(*stackBytes / 16, BLOCK), 1, 1},
                            BLOCK,
                            {i32(*inBytes),
                             i32(*stackBytes),
                             i32(p.n),
                             i32(di),
                             i32(dout),
                             i32(hi),
                             i32(wi),
                             i32(inC)}};
    }
    plan.conv = {{std::min(*items, MAX_GRID), 1, 1},
                 CONV_BLOCK,
                 {i32(instance.zs ? *stackBytes : *inBytes),
                  i32(*fmtBytes),
                  i32(instance.split > 1 ? *partialBytes : *outBytes),
                  i32(p.n),
                  i32(instance.zs ? dout : di),
                  i32(hi),
                  i32(wi),
                  i32(dout),
                  i32(ho),
                  i32(wo),
                  i32(instance.zs ? STACK_CHANNELS : inC),
                  i32(outK)}};
    plan.secondOffset = ceilDiv(*fmtBytes, ALIGNMENT) * ALIGNMENT;
    plan.workspaceBytes = plan.secondOffset + *stackBytes + *partialBytes;
    // Rounds of one tile per compute unit, a tile's chunks each its rows' products and an
    // overhead; then the fold's pass over the partials.
    plan.cost = 0.33
                * static_cast<double>(ceilDiv(*items, MAX_GRID) * ceilDiv(chunks, instance.split)
                                      * (instance.wp * instance.kw16 + 6));
    if(instance.split > 1)
    {
        plan.fold = Launch{{ceilDiv(*outBytes / 2, BLOCK * 8), 1, 1},
                           BLOCK,
                           {i32(*partialBytes),
                            i32(*partialBytes),
                            i32(*outBytes),
                            i32(p.n * dout),
                            1,
                            1,
                            i32(ho),
                            i32(wo),
                            1,
                            i32(inC),
                            i32(outK),
                            0,
                            0,
                            0,
                            i32(ho * wo * outK),
                            i32(wo * outK),
                            i32(outK)}};
        plan.cost += 8.0 + static_cast<double>(*partialBytes) / 3.0e6;
    }
    for(const auto* launch : {&plan.fmt,
                              &plan.conv,
                              plan.stack ? &*plan.stack : &plan.fmt,
                              plan.fold ? &*plan.fold : &plan.fmt})
    {
        if(!conv_aot::gridFits(launch->grid, launch->block, conv_aot::I32_MAX))
        {
            return std::nullopt;
        }
    }
    return plan;
}

/// Whether another shipped instance is faster than @p instance on @p p, whose plan is
/// @p plan. Of the unsplit forward tiles, one of 192 output channels loses to those of 128, and
/// one of 64 to that of 192, unless it is the shortest and all its tiles run in one round of the
/// compute units. The tuner's warm samples do not tell them apart.
inline bool outclassed(const Instance& instance, const conv_aot::Problem3d& p, const Plan& plan)
{
    constexpr int64_t MAX_GRID = 256;
    if(instance.direction != conv_aot::Direction::FWD || instance.split > 1 || p.k % 192 != 0)
    {
        return false;
    }
    const bool oneRound = instance.wp == 5 && plan.conv.grid[0] < MAX_GRID;
    return (instance.tileK() == 64 && !oneRound) || (instance.tileK() == 192 && p.k % 128 == 0);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_dense
