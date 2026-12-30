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
#include "engines/kernel_ingestor_engine/packs/ConvIg3dGeometry.hpp"

/// @file ConvIg3dSpatialGeometry.hpp
/// The 1x3x3 instances of the native-NCDHW implicit-GEMM pack: rocKE's conv_ig2_ncdhw.py,
/// one launch on the graph's own tensors. This header restates its instance ids
/// (builders/common/convolution3d_ncdhw_ig2.py), ig2_ncdhw_reason()'s rules on the problem,
/// ig2_ncdhw_arg_values() and grid().
namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d::spatial
{

constexpr std::string_view INSTANCE_PREFIX = "conv3d_ig2-";
constexpr int64_t READ = 8; ///< pixels, or channels, of a 16-byte read

/// One packaged instance (Ig2NcdhwSpec), read off its instance_id.
struct Instance
{
    conv_aot::Direction direction = conv_aot::Direction::FWD;
    int64_t stride = 0; ///< in-plane
    int64_t rows = 0; ///< image rows of a tile
    int64_t columns = 0; ///< pixels of a row it covers
    int64_t tileN = 0;
    int64_t channels = 0; ///< reduction channels of a K tile
    int64_t warpM = 0;
    int64_t warpN = 0;
    int64_t atomM = 0; ///< 32: 32x32x16, 16: 16x16x32
    int64_t reads = 0; ///< reads that cover an input row of the tile
    int64_t planes = 0; ///< plane borders a tile may cross
    int64_t ahead = 0;

    int64_t blockThreads() const
    {
        return warpM * warpN * WAVE_SIZE;
    }
};

/// The instance @p id names; nullopt when it is not a conv3d_ig2 id.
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
    if(!eat("fp16") || !number("-s", s.stride) || !number("-t", s.rows) || !number("x", s.columns)
       || !number("x", s.tileN) || !number("x", s.channels) || !number("-w", s.warpM)
       || !number("x", s.warpN) || !number("-a", s.atomM) || !number("-q", s.reads)
       || !number("-p", s.planes) || !number("-pg", s.ahead) || !id.empty())
    {
        return std::nullopt;
    }
    return s.stride <= 2 && (s.atomM == 16 || s.atomM == 32)
                   && s.blockThreads() <= conv_aot::MAX_BLOCK_THREADS
               ? std::optional<Instance>(s)
               : std::nullopt;
}

/// Whether @p match is a graph the packaged instances cover: fp16, ungrouped, undilated,
/// activations packed NCDHW, a 1x3x3 KCZYX filter with an in-plane padding of 1 and stride of
/// 1 or 2, no depth stride or padding, input channels in whole eights.
inline bool covers(const conv_aot::Match3d& match)
{
    using conv_aot::Layout;
    const auto& p = match.problem;
    return match.direction != conv_aot::Direction::WGRAD
           && match.dtype == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
           && match.layouts[0] == Layout::NCHW && match.layouts[1] == Layout::NCHW
           && match.layouts[2] == Layout::NCHW && p.groups == 1 && p.z == 1 && p.y == 3 && p.x == 3
           && p.padD == 0 && p.padH == 1 && p.padW == 1 && p.strideD == 1
           && (p.strideH == 1 || p.strideH == 2) && p.strideW == p.strideH && p.dilationD == 1
           && p.dilationH == 1 && p.dilationW == 1 && p.c % READ == 0;
}

/// ig2_ncdhw_arg_names(): three pointers, then these.
constexpr std::array<std::string_view, KERNARG_NAMES.size()> SPATIAL_KERNARG_NAMES{
    "A_bytes",   "B_bytes",    "D_bytes",   "p_Cr",       "p_Cn",      "p_Ah",
    "p_Aw",      "p_Dh",       "p_Dw",      "p_Mw",       "p_rows",    "p_pln",
    "p_Tw",      "p_Mh",       "p_Av",      "p_Dd",       "p_Tw_mult", "p_Tw_shift",
    "p_Mh_mult", "p_Mh_shift", "p_Av_mult", "p_Av_shift", "p_Dd_mult", "p_Dd_shift"};

/// The launch of @p s on @p match; nullopt when the instance does not serve it.
inline std::optional<Plan> plan(const Instance& s, const conv_aot::Match3d& match)
{
    using conv_aot::boundedProduct;
    using conv_aot::ceilDiv;
    const auto& p = match.problem;
    if(!covers(match) || s.direction != match.direction || s.stride != p.strideH)
    {
        return std::nullopt;
    }
    const bool dgrad = s.direction == conv_aot::Direction::DGRAD;
    // Backward-data at stride 2: a tile element is a 2 x 2 cell of output pixels.
    const bool cells = dgrad && s.stride == 2;
    if(cells && p.wi % 2 == 1)
    {
        return std::nullopt;
    }
    const auto x = boundedProduct({2, p.n, p.c, p.di, p.hi, p.wi});
    const auto y = boundedProduct({2, p.n, p.k, p.dout, p.ho, p.wo});
    const auto w = boundedProduct({2, p.k, p.c, 9});
    constexpr int64_t BYTES_MAX = conv_aot::I32_MAX - 64;
    if(!x || !y || !w || std::max({*x, *y, *w}) > BYTES_MAX)
    {
        return std::nullopt;
    }
    // The rows and pixels of a plane the tiles walk, and the input's.
    const auto height = cells || !dgrad ? p.ho : p.hi;
    const auto width = cells || !dgrad ? p.wo : p.wi;
    const auto inputHeight = dgrad ? p.ho : p.hi;
    const auto inputWidth = dgrad ? p.wo : p.wi;
    if(width < s.columns || ceilDiv(s.rows - 1, height) > s.planes)
    {
        return std::nullopt;
    }
    // No tile reads a longer stretch of an input row than the instance's reads cover.
    const auto step = dgrad ? 1 : s.stride;
    const auto lead = cells ? 0 : 1;
    const auto window = step * (s.columns - 1) + 2 + lead;
    const auto across = ceilDiv(width, s.columns);
    for(int64_t tile = 0; tile < across; ++tile)
    {
        const auto first = std::min(tile * s.columns, width - s.columns) * step - lead;
        if(std::min(first + window, inputWidth) - std::max<int64_t>(first, 0) > READ * s.reads)
        {
            return std::nullopt;
        }
    }
    const auto planes = p.n * p.di;
    const auto reduction = dgrad ? p.k : p.c;
    const auto free = dgrad ? p.c : p.k;
    Plan result;
    result.grid = {ceilDiv(free, s.tileN), ceilDiv(planes * height, s.rows) * across, 1};
    result.block = s.blockThreads();
    if(!conv_aot::gridFits(result.grid, result.block, conv_aot::I32_MAX))
    {
        return std::nullopt;
    }
    // The engine's choice, not the kernel's limit: with half of the compute units idle, the
    // direct kernels of the folded problem are faster at stride 2 and the tuner's timings too
    // close to tell.
    if(cells && !match.packsOnly && 2 * result.grid[0] * result.grid[1] <= match.computeUnits)
    {
        return std::nullopt;
    }
    result.bytes = dgrad ? std::array<int64_t, 3>{*y, *w, *x} : std::array<int64_t, 3>{*x, *w, *y};
    const auto acrossDivision = conv_aot::magicDivision(across);
    const auto heightDivision = conv_aot::magicDivision(height);
    const auto inputDivision = conv_aot::magicDivision(inputHeight + 1);
    const auto planeDivision = conv_aot::magicDivision(p.di);
    if(!acrossDivision || !heightDivision || !inputDivision || !planeDivision)
    {
        return std::nullopt;
    }
    const auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    result.args = {i32(result.bytes[0]),
                   i32(result.bytes[1]),
                   i32(result.bytes[2]),
                   i32(reduction),
                   i32(free),
                   i32(inputHeight),
                   i32(inputWidth),
                   i32(dgrad ? p.hi : p.ho),
                   i32(dgrad ? p.wi : p.wo),
                   i32(width),
                   i32(planes * height),
                   i32(planes),
                   i32(across),
                   i32(height),
                   i32(inputHeight + 1),
                   i32(p.di),
                   acrossDivision->multiplier,
                   acrossDivision->shift,
                   heightDivision->multiplier,
                   heightDivision->shift,
                   inputDivision->multiplier,
                   inputDivision->shift,
                   planeDivision->multiplier,
                   planeDivision->shift};
    // Rounds of one workgroup per compute unit; each K tile costs its MFMAs and a fixed part.
    constexpr int64_t TAPS = 9;
    const auto tiles = ceilDiv(reduction, s.ahead * s.channels) * s.ahead;
    const auto atomK = s.atomM == 32 ? 16 : 32;
    const auto cycles = ceilDiv(s.rows * s.columns, s.warpM * s.atomM)
                        * (s.tileN / (s.warpN * s.atomM)) * (TAPS * s.channels / atomK)
                        * (s.atomM == 32 ? 64 : 32);
    result.cost = static_cast<double>(ceilDiv(result.grid[0] * result.grid[1], match.computeUnits))
                  * static_cast<double>(tiles * (cycles + 400) + 3000);
    return result;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_ig3d::spatial
