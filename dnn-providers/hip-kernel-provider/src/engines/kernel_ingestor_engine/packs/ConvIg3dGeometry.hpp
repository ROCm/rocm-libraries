// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvIg3dGeometry.hpp
/// Native-NCDHW implicit-GEMM 3x1x1 and 1x1x1 instances of hipkernel:Gfx950ConvFwdAot and
/// hipkernel:Gfx950ConvDgradAot: rocKE's conv_ig_ncdhw.py, one launch on the graph's own
/// tensors. This header restates its instance ids (builders/common/convolution3d_ncdhw_ig.py),
/// ig_ncdhw_reason()'s rules on the problem, ig_ncdhw_arg_values() and grid().
namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d
{

constexpr int64_t WAVE_SIZE = 64;
constexpr std::string_view INSTANCE_PREFIX = "conv3d_ig-";

/// One packaged instance (IgNcdhwSpec), read off its instance_id.
struct Instance
{
    conv_aot::Direction direction = conv_aot::Direction::FWD;
    int64_t taps = 0; ///< the filter's depth taps, 3 or 1
    int64_t stride = 0; ///< in-plane; 2 only for one tap
    int64_t tileM = 0;
    int64_t tileN = 0;
    int64_t tileK = 0;
    int64_t warpM = 0;
    int64_t warpN = 0;
    int64_t atomM = 0; ///< 32: 32x32x16, 16: 16x16x32
    int64_t run = 0; ///< pixels of a run
    int64_t loadK = 0;
    int64_t ahead = 0;

    int64_t blockThreads() const
    {
        return warpM * warpN * WAVE_SIZE;
    }
};

/// The instance @p id names; nullopt when it is not a conv3d_ig id.
inline std::optional<Instance> parseInstance(std::string_view id)
{
    const auto eat = [&id](std::string_view token) {
        if(id.substr(0, token.size()) != token)
        {
            return false;
        }
        id.remove_prefix(token.size());
        return true;
    };
    // @p tag, then a positive decimal.
    const auto number = [&](std::string_view tag, int64_t& value) {
        if(!eat(tag))
        {
            return false;
        }
        const auto [end, error] = std::from_chars(id.data(), id.data() + id.size(), value);
        id.remove_prefix(static_cast<size_t>(end - id.data()));
        return error == std::errc{} && value >= 1 && value <= conv_aot::MAX_BLOCK_THREADS;
    };
    Instance s;
    if(!eat(INSTANCE_PREFIX))
    {
        return std::nullopt;
    }
    if(eat("dgrad-"))
    {
        s.direction = conv_aot::Direction::DGRAD;
    }
    else if(!eat("fwd-"))
    {
        return std::nullopt;
    }
    if(!eat("fp16") || !number("-z", s.taps) || !number("-s", s.stride) || !number("-t", s.tileM)
       || !number("x", s.tileN) || !number("x", s.tileK) || !number("-w", s.warpM)
       || !number("x", s.warpN) || !number("-a", s.atomM) || !number("-mv", s.run)
       || !number("-akv", s.loadK) || !number("-pg", s.ahead) || !id.empty())
    {
        return std::nullopt;
    }
    const bool filter = s.stride == 1 ? s.taps == 3 : s.stride == 2 && s.taps == 1;
    return filter && (s.atomM == 16 || s.atomM == 32) && (s.run == 4 || s.run == 8)
                   && s.blockThreads() <= conv_aot::MAX_BLOCK_THREADS
               ? std::optional<Instance>(s)
               : std::nullopt;
}

/// Whether @p match is a graph the packaged instances cover: fp16, ungrouped, undilated,
/// activations packed NCDHW, with a 3x1x1 KCZYX filter (depth stride 1 or 2, depth padding 0
/// or 1, no in-plane stride or padding) or a 1x1x1 one (the same bytes in both layouts) at
/// stride 2 on every axis.
inline bool covers(const conv_aot::Match3d& match)
{
    using conv_aot::Layout;
    const auto& p = match.problem;
    if(match.direction == conv_aot::Direction::WGRAD
       || match.dtype != hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
       || match.layouts[0] != Layout::NCHW || match.layouts[2] != Layout::NCHW || p.groups != 1
       || p.y != 1 || p.x != 1 || p.padH != 0 || p.padW != 0 || p.dilationD != 1 || p.dilationH != 1
       || p.dilationW != 1)
    {
        return false;
    }
    if(p.z == 3)
    {
        return match.layouts[1] == Layout::NCHW && p.strideH == 1 && p.strideW == 1
               && (p.strideD == 1 || p.strideD == 2) && p.padD <= 1;
    }
    return p.z == 1 && p.padD == 0 && p.strideD == 2 && p.strideH == 2 && p.strideW == 2;
}

/// ig_ncdhw_arg_names(): three pointers, then these.
constexpr std::array<std::string_view, 24> KERNARG_NAMES{
    "A_bytes",   "B_bytes",    "D_bytes",   "p_Cr",       "p_Cn",      "p_Da",
    "p_Dm",      "p_Hm",       "p_L",       "p_Db",       "p_Hb",      "p_Wb",
    "p_sD",      "p_pD",       "p_runs",    "p_Rl",       "p_Rl_mult", "p_Rl_shift",
    "p_Hm_mult", "p_Hm_shift", "p_Dm_mult", "p_Dm_shift", "p_gn",      "p_gm"};

/// One launch: its grid, block and the kernargs after the three pointers.
struct Plan
{
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
    std::array<int32_t, KERNARG_NAMES.size()> args{};
    /// The bytes of A, B and D.
    std::array<int64_t, 3> bytes{};
    /// A static cost: MFMA cycles of the busiest compute unit's waves, about.
    double cost = 0.0;
};

/// The launch of @p s on @p match; nullopt when the instance does not serve it.
inline std::optional<Plan> plan(const Instance& s, const conv_aot::Match3d& match)
{
    using conv_aot::boundedProduct;
    using conv_aot::ceilDiv;
    const auto& p = match.problem;
    if(!covers(match) || s.direction != match.direction || s.taps != p.z || s.stride != p.strideH)
    {
        return std::nullopt;
    }
    const bool dgrad = s.direction == conv_aot::Direction::DGRAD;
    const bool strided = s.stride == 2;
    // The read of X's last pixel would be one element past its end.
    if(strided && !dgrad && p.di % 2 == 1 && p.hi % 2 == 1 && p.wi % 2 == 1)
    {
        return std::nullopt;
    }
    const auto x = boundedProduct({2, p.n, p.c, p.di, p.hi, p.wi});
    const auto y = boundedProduct({2, p.n, p.k, p.dout, p.ho, p.wo});
    const auto w = boundedProduct({2, p.k, p.c, p.z});
    constexpr int64_t BYTES_MAX = conv_aot::I32_MAX - 64;
    if(!x || !y || !w || std::max({*x, *y, *w}) > BYTES_MAX)
    {
        return std::nullopt;
    }
    // The image M walks: planes, rows (strided only) and the contiguous line of a row.
    const auto planes = !strided && dgrad ? p.di : p.dout;
    const auto rows = strided ? p.ho : 1;
    const auto line = strided ? p.wo : p.ho * p.wo;
    if(line < s.run)
    {
        return std::nullopt;
    }
    const auto lineRuns = ceilDiv(line, s.run);
    const auto runs = p.n * planes * rows * lineRuns;
    const auto reduction = dgrad ? p.k : p.c;
    const auto free = dgrad ? p.c : p.k;
    Plan result;
    result.grid = {ceilDiv(free, s.tileN), ceilDiv(runs * s.run, s.tileM), 1};
    result.block = s.blockThreads();
    if(!conv_aot::gridFits(result.grid, result.block, conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    result.bytes = dgrad ? std::array<int64_t, 3>{*y, *w, *x} : std::array<int64_t, 3>{*x, *w, *y};
    const auto runDivision = conv_aot::magicDivision(lineRuns);
    const auto rowDivision = conv_aot::magicDivision(rows);
    const auto planeDivision = conv_aot::magicDivision(planes);
    if(!runDivision || !rowDivision || !planeDivision)
    {
        return std::nullopt;
    }
    const auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    result.args = {i32(result.bytes[0]),
                   i32(result.bytes[1]),
                   i32(result.bytes[2]),
                   i32(reduction),
                   i32(free),
                   i32(dgrad ? p.dout : p.di),
                   i32(planes),
                   i32(rows),
                   i32(line),
                   i32(p.di),
                   i32(p.hi),
                   i32(p.wi),
                   i32(p.strideD),
                   i32(p.padD),
                   i32(runs),
                   i32(lineRuns),
                   runDivision->multiplier,
                   runDivision->shift,
                   rowDivision->multiplier,
                   rowDivision->shift,
                   planeDivision->multiplier,
                   planeDivision->shift,
                   i32(result.grid[0]),
                   i32(result.grid[1])};
    // Rounds of one workgroup per compute unit; each K tile costs its MFMAs and a fixed part.
    constexpr int64_t COMPUTE_UNITS = 256;
    const auto loop = s.ahead * s.tileK;
    const auto tiles = ceilDiv(reduction * s.taps, loop) * s.ahead;
    const auto atomK = s.atomM == 32 ? 16 : 32;
    const auto cycles = (s.tileM / (s.warpM * s.atomM)) * (s.tileN / (s.warpN * s.atomM))
                        * (s.tileK / atomK) * (s.atomM == 32 ? 64 : 32);
    result.cost = static_cast<double>(ceilDiv(result.grid[0] * result.grid[1], COMPUTE_UNITS))
                  * static_cast<double>(tiles * (cycles + 400) + 3000);
    return result;
}

/// The fallback rank of a kernel that serves the graph, in (2, 3): above every implicit-GEMM
/// plan of the folded 2-D problem, which adds layout copies; the cheaper plan first.
inline double score(const Plan& launch)
{
    return 2.0 + 1.0 / (1.0 + launch.cost / 1.0e5);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d
