// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvDw3dGeometry.hpp
/// Native-NCDHW depthwise 3-D conv instances of the gfx950 and gfx942 conv AOT engines: rocKE's
/// conv3d_direct_ncdhw_dw.py, one launch on the graph's own tensors in every direction.
/// This header restates its instance ids (builders/common/convolution3d_ncdhw_dw.py),
/// validate() rules on the problem and grid().
namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
{

constexpr int64_t WAVE_SIZE = 64;
constexpr int64_t ELEMENT_BYTES = 2;
/// OOB_BASE of conv_direct_nchw_common.py: no tensor may reach the masked-access offset.
constexpr int64_t OOB_BASE = 0x7F000000;
constexpr std::string_view INSTANCE_PREFIX = "conv3d_dw-";

/// One packaged instance, read off its instance_id.
struct Instance
{
    conv_aot::Direction direction = conv_aot::Direction::FWD;
    bool bf16 = false;
    std::array<int64_t, 3> filter{};
    std::array<int64_t, 3> stride{};
    std::array<int64_t, 3> pad{};
    /// Outputs (D, H, W) of a workgroup's tile, and of one thread.
    std::array<int64_t, 3> tile{};
    std::array<int64_t, 3> rep{};
    int64_t planes = 1;
    /// wgrad: one workgroup per channel and depth tap.
    bool splitZ = false;
    /// wgrad: the next unit's loads are issued before the current unit is computed (same launch).
    bool prefetch = false;

    int64_t blockThreads() const
    {
        return planes * (tile[0] / rep[0]) * (tile[1] / rep[1]) * (tile[2] / rep[2]);
    }
};

namespace detail
{

/// Consumes @p token from the front of @p text.
inline bool eat(std::string_view& text, std::string_view token)
{
    if(text.substr(0, token.size()) != token)
    {
        return false;
    }
    text.remove_prefix(token.size());
    return true;
}

/// Consumes a positive-or-zero decimal of at most 6 digits.
inline bool number(std::string_view& text, int64_t& value)
{
    size_t digits = 0;
    value = 0;
    while(digits < text.size() && text[digits] >= '0' && text[digits] <= '9')
    {
        value = value * 10 + (text[digits] - '0');
        ++digits;
    }
    text.remove_prefix(digits);
    return digits >= 1 && digits <= 6;
}

/// Consumes "<tag>AxBxC".
inline bool triple(std::string_view& text, std::string_view tag, std::array<int64_t, 3>& values)
{
    return eat(text, tag) && number(text, values[0]) && eat(text, "x") && number(text, values[1])
           && eat(text, "x") && number(text, values[2]);
}

} // namespace detail

/// The instance @p id names; nullopt when it is not a conv3d_dw id.
inline std::optional<Instance> parseInstance(std::string_view id)
{
    using namespace detail;
    Instance s;
    if(!eat(id, INSTANCE_PREFIX))
    {
        return std::nullopt;
    }
    if(eat(id, "fwd-"))
    {
        s.direction = conv_aot::Direction::FWD;
    }
    else if(eat(id, "dgrad-"))
    {
        s.direction = conv_aot::Direction::DGRAD;
    }
    else if(eat(id, "wgrad-"))
    {
        s.direction = conv_aot::Direction::WGRAD;
    }
    else
    {
        return std::nullopt;
    }
    s.bf16 = eat(id, "bf16-");
    if(!s.bf16 && !eat(id, "fp16-"))
    {
        return std::nullopt;
    }
    if(!triple(id, "f", s.filter) || !triple(id, "-s", s.stride) || !triple(id, "-p", s.pad)
       || !triple(id, "-t", s.tile) || !triple(id, "-b", s.rep) || !eat(id, "-pl")
       || !number(id, s.planes))
    {
        return std::nullopt;
    }
    s.splitZ = eat(id, "-sz");
    s.prefetch = eat(id, "-pf");
    const auto positive = [](const std::array<int64_t, 3>& v) {
        return std::all_of(v.begin(), v.end(), [](int64_t e) { return e >= 1; });
    };
    if(!id.empty() || !positive(s.filter) || !positive(s.stride) || !positive(s.tile)
       || !positive(s.rep) || s.planes < 1
       || (s.splitZ && s.direction != conv_aot::Direction::WGRAD)
       || (s.prefetch && s.direction != conv_aot::Direction::WGRAD))
    {
        return std::nullopt;
    }
    return s;
}

/// Whether @p match is a graph the packaged instances cover: fp16 depthwise 3x3x3, "same"
/// padded, stride 1 or 2 on every axis, X and Y packed NCDHW (a depthwise filter reads the
/// same in both layouts).
inline bool covers(const conv_aot::Match3d& match)
{
    const auto& p = match.problem;
    return match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
           && match.layouts[0] == conv_aot::Layout::NCHW
           && match.layouts[2] == conv_aot::Layout::NCHW && p.groups == p.c && p.k == p.c && p.c > 1
           && p.z == 3 && p.y == 3 && p.x == 3 && p.padD == 1 && p.padH == 1 && p.padW == 1
           && p.dilationD == 1 && p.dilationH == 1 && p.dilationW == 1 && p.strideD == p.strideH
           && p.strideD == p.strideW && (p.strideD == 1 || p.strideD == 2);
}

/// One launch: its grid, block and the kernargs after the three pointers.
struct Plan
{
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
    /// A_bytes, B_bytes, D_bytes, then KERNARG_NAMES.
    std::array<int32_t, 11> args{};
    /// The part of the launched tiles' outputs that exist: the fallback score.
    double utilization = 0.0;
};

/// ARG_NAMES of conv3d_direct_ncdhw_dw.py: three pointers, then these.
constexpr std::array<std::string_view, 6> LEADING_NAMES{
    "A", "B", "D", "A_bytes", "B_bytes", "D_bytes"};
constexpr std::array<std::string_view, 8> KERNARG_NAMES{
    "p_N", "p_C", "p_Di", "p_Hi", "p_Wi", "p_Do", "p_Ho", "p_Wo"};

/// The launch of @p s on @p match; nullopt when the instance does not serve it.
inline std::optional<Plan> plan(const Instance& s, const conv_aot::Match3d& match)
{
    using conv_aot::Direction;
    const auto& p = match.problem;
    const bool bf16 = match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    if(!covers(match) || s.direction != match.direction || s.bf16 != bf16
       || s.filter != std::array<int64_t, 3>{p.z, p.y, p.x}
       || s.stride != std::array<int64_t, 3>{p.strideD, p.strideH, p.strideW}
       || s.pad != std::array<int64_t, 3>{p.padD, p.padH, p.padW})
    {
        return std::nullopt;
    }
    const auto x = conv_aot::wideProduct({ELEMENT_BYTES, p.n, p.c, p.di, p.hi, p.wi});
    const auto y = conv_aot::wideProduct({ELEMENT_BYTES, p.n, p.c, p.dout, p.ho, p.wo});
    const auto w = conv_aot::wideProduct({ELEMENT_BYTES, p.c, p.z, p.y, p.x});
    if(!x || !y || !w || *x > OOB_BASE || *y > OOB_BASE || *w > OOB_BASE)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 3> out = s.direction == Direction::DGRAD
                                           ? std::array<int64_t, 3>{p.di, p.hi, p.wi}
                                           : std::array<int64_t, 3>{p.dout, p.ho, p.wo};
    int64_t tiles = 1;
    double used = 1.0;
    for(size_t axis = 0; axis < 3; ++axis)
    {
        const auto n = conv_aot::ceilDiv(out[axis], s.tile[axis]);
        tiles *= n;
        used *= static_cast<double>(out[axis]) / static_cast<double>(n * s.tile[axis]);
    }
    Plan result;
    result.utilization = used;
    result.block = s.blockThreads();
    std::array<int64_t, 3> bytes{};
    switch(s.direction)
    {
    case Direction::FWD:
        bytes = {*x, *w, *y};
        result.grid[0] = tiles * conv_aot::ceilDiv(p.n * p.c, s.planes);
        break;
    case Direction::DGRAD:
        bytes = {*y, *w, *x};
        result.grid[0] = tiles * conv_aot::ceilDiv(p.n * p.c, s.planes);
        break;
    case Direction::WGRAD:
        bytes = {*y, *x, *w};
        result.grid = {p.c, s.splitZ ? p.z : 1, 1};
        break;
    default:
        return std::nullopt;
    }
    if(!conv_aot::gridFits(result.grid, result.block, conv_aot::MAX_DISPATCH_ITEMS))
    {
        return std::nullopt;
    }
    const auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    result.args = {i32(bytes[0]),
                   i32(bytes[1]),
                   i32(bytes[2]),
                   i32(p.n),
                   i32(p.c),
                   i32(p.di),
                   i32(p.hi),
                   i32(p.wi),
                   i32(p.dout),
                   i32(p.ho),
                   i32(p.wo)};
    return result;
}

/// The fallback rank of @p s among the instances that serve a graph, in (0, 2): the
/// fuller tiles first, then the larger ones (fewer halo reloads), then split-z.
inline double score(const Instance& s, const Plan& launch)
{
    const auto volume = static_cast<double>(s.tile[0] * s.tile[1] * s.tile[2]);
    return launch.utilization + volume * 1e-6 + (s.splitZ ? 1e-7 : 0.0);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_dw3d
