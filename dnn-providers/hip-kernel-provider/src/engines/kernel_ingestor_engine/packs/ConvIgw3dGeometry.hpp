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

/// @file ConvIgw3dGeometry.hpp
/// Native-NCDHW implicit-GEMM backward-weight instances of hipkernel:Gfx950ConvWgradAot and
/// hipkernel:Gfx942ConvWgradAot: rocKE's conv_igw_ncdhw.py on the graph's own tensors, one
/// launch or a launch per piece of the reduction and a fold. This header restates its instance ids
/// (builders/common/convolution3d_ncdhw_igw.py), igw_reason()'s rules on the problem,
/// igw_pieces(), igw_arg_values() and grid(), and the fold's.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d
{

constexpr int64_t WAVE_SIZE = 64;
constexpr int64_t CHIPLETS = 8;
constexpr std::string_view INSTANCE_PREFIX = "conv3d_igw-";
/// The launches of a split instance's `sources`.
constexpr const char* CONV_LAUNCH = "conv";
constexpr const char* FOLD_LAUNCH = "fold";
/// The default IgwFoldSpec's partials in flight and threads, and the elements a thread folds.
constexpr int64_t FOLD_UNROLL = 8;
constexpr int64_t FOLD_THREADS = 256;
constexpr int64_t FOLD_RUN = 8;
/// On gfx950 a single depth-filter launch with a larger K tile serves short reductions only.
constexpr int64_t SINGLE_TILE_K = 256;
constexpr int64_t GFX942_COMPUTE_UNITS = conv_aot::planComputeUnits(conv_aot::GFX942.arch);

/// One packaged instance (IgwSpec), read off its instance_id.
struct Instance
{
    int64_t filterPlanes = 1; ///< of an image filter
    int64_t filterRows = 0; ///< 3 with one column: the depth planes
    int64_t filterColumns = 0;
    int64_t strideRow = 0;
    int64_t strideColumn = 0;
    int64_t channels = 0; ///< input channels, times filter planes, of a tile
    int64_t tileN = 0;
    int64_t rows = 0; ///< output rows and pixels of a K tile
    int64_t pixels = 0;
    int64_t warpM = 0;
    int64_t warpN = 0;
    int64_t atomM = 0; ///< 32: 32x32x16, 16: 16x16x32
    int64_t ahead = 0;
    bool split = false;
    int64_t foldUnroll = FOLD_UNROLL;
    int64_t foldThreads = FOLD_THREADS;
    int64_t foldWays = 1; ///< threads that share an element's partials

    bool depth() const
    {
        return filterRows == 3 && filterColumns == 1;
    }
    int64_t taps() const
    {
        return filterRows * filterColumns;
    }
    int64_t blockThreads() const
    {
        return warpM * warpN * WAVE_SIZE;
    }
};

/// The instance @p id names; nullopt when it is not a conv3d_igw id.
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
    if(!eat(INSTANCE_PREFIX) || !eat("fp16"))
    {
        return std::nullopt;
    }
    constexpr std::string_view THREE_PLANES = "-f3x";
    // "-f3x7x7", not "-f3x1".
    if(id.substr(0, THREE_PLANES.size()) == THREE_PLANES && id.size() > THREE_PLANES.size() + 1
       && id[THREE_PLANES.size() + 1] == 'x')
    {
        s.filterPlanes = 3;
        id.remove_prefix(THREE_PLANES.size());
    }
    if(!number(s.filterPlanes == 3 ? "" : "-f", s.filterRows) || !number("x", s.filterColumns)
       || !number("-s", s.strideRow) || !number("x", s.strideColumn) || !number("-t", s.channels)
       || !number("x", s.tileN) || !number("-k", s.rows) || !number("x", s.pixels)
       || !number("-w", s.warpM) || !number("x", s.warpN) || !number("-a", s.atomM)
       || !number("-pg", s.ahead))
    {
        return std::nullopt;
    }
    s.split = eat("-split");
    if(s.split && !id.empty()
       && (!number("-u", s.foldUnroll) || !number("b", s.foldThreads) || !number("y", s.foldWays)
           || !id.empty() || s.foldUnroll > 32 || s.foldThreads % s.foldWays != 0))
    {
        return std::nullopt;
    }
    const auto odd = [](int64_t v) { return v % 2 == 1 && v <= 7; };
    return (s.split || id == "-single") && odd(s.filterRows) && odd(s.filterColumns)
                   && s.strideRow <= 2 && s.strideColumn <= 2 && (!s.depth() || s.strideColumn == 1)
                   && (s.filterPlanes == 1 || s.filterColumns > 1)
                   && (s.atomM == 16 || s.atomM == 32)
                   && s.blockThreads() <= conv_aot::MAX_BLOCK_THREADS
               ? std::optional<Instance>(s)
               : std::nullopt;
}

/// Whether @p match is a graph the packaged instances cover: fp16, ungrouped, undilated,
/// tensors packed NCDHW with "same" padding and one of these KCZYX filters: 3x1x1 at an
/// in-plane stride of 1, 1x3x3, 1x7x7 or 3x7x7 at one stride of 1 or 2 on rows and columns, or
/// 1x1x1 (the same bytes in both layouts) at stride 2 on every axis.
inline bool covers(const conv_aot::Match3d& match)
{
    using conv_aot::Layout;
    const auto& p = match.problem;
    if(match.direction != conv_aot::Direction::WGRAD
       || match.dtype != hipdnn_flatbuffers_sdk::data_objects::DataType::HALF
       || match.layouts[0] != Layout::NCHW || match.layouts[2] != Layout::NCHW || p.groups != 1
       || p.dilationD != 1 || p.dilationH != 1 || p.dilationW != 1 || p.padD != p.z / 2
       || p.padH != p.y / 2 || p.padW != p.x / 2 || p.strideH != p.strideW || p.strideD > 2
       || p.strideH > 2)
    {
        return false;
    }
    if(p.z * p.y * p.x == 1)
    {
        return p.strideD == 2 && p.strideH == 2;
    }
    if(match.layouts[1] != Layout::NCHW)
    {
        return false;
    }
    if(p.y != p.x)
    {
        return false;
    }
    return p.z == 1 ? p.y == 3 || p.y == 7 : p.z == 3 && (p.y == 7 || (p.y == 1 && p.strideH == 1));
}

/// igw_arg_names(): three pointers, then these.
constexpr std::array<std::string_view, 37> KERNARG_NAMES{
    "A_bytes",    "B_bytes",   "D_bytes",    "p_C",      "p_K",       "x_img",      "x_dep",
    "x_ch",       "x_row",     "y_img",      "y_dep",    "y_ch",      "y_row",      "p_N",
    "p_Ri",       "p_Ro",      "p_Li",       "p_Lo",     "p_T",       "p_Dm",       "p_rw",
    "p_cw",       "p_P",       "p_gn",       "p_gm",     "p_Dm_mult", "p_Dm_shift", "p_rw_mult",
    "p_rw_shift", "p_cw_mult", "p_cw_shift", "p_P_mult", "p_P_shift", "p_gn_mult",  "p_gn_shift",
    "p_gt_mult",  "p_gt_shift"};
/// igw_fold_arg_names(): two pointers, then these.
constexpr std::array<std::string_view, 2> FOLD_KERNARG_NAMES{"p_E", "p_P"};

/// A launch's grid and block.
struct Step
{
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
};

/// The launches of an instance on a graph, and the kernargs after their pointers.
struct Plan
{
    Step conv;
    std::array<int32_t, KERNARG_NAMES.size()> args{};
    Step fold; ///< a split instance's
    std::array<int32_t, FOLD_KERNARG_NAMES.size()> foldArgs{};
    int64_t workspaceBytes = 0; ///< the fp32 partials; 0 for a single launch
    /// The bytes of X, dY and dW.
    std::array<int64_t, 3> bytes{};
    /// A static cost: MFMA cycles of the busiest compute unit's waves, about.
    double cost = 0.0;
};

/// igw_pieces()'s choice, the K tiles aside: the pieces a chiplet reduces @p outputs output
/// tiles in, about a workgroup per compute unit. On gfx942 one round of workgroups, and a
/// second one only where the first leaves over a third of the units idle.
constexpr int64_t piecesPerChiplet(int64_t outputs, int64_t computeUnits)
{
    const auto units = computeUnits / CHIPLETS;
    if(computeUnits == GFX942_COMPUTE_UNITS)
    {
        const auto round = units / outputs;
        return 3 * round * outputs < 2 * units ? round + 1 : round;
    }
    return std::max<int64_t>(1, (units + outputs / 2) / outputs);
}

/// The launches of @p s on @p match; nullopt when the instance does not serve it.
inline std::optional<Plan> plan(const Instance& s, const conv_aot::Match3d& match)
{
    using conv_aot::boundedProduct;
    using conv_aot::ceilDiv;
    const auto& p = match.problem;
    if(!covers(match))
    {
        return std::nullopt;
    }
    const bool depth = s.depth();
    if(depth ? p.z != 3 || p.y != 1 || p.strideD != s.strideRow
             : p.z != s.filterPlanes || p.y != s.filterRows || p.x != s.filterColumns
                   || p.strideH != s.strideRow || p.strideW != s.strideColumn)
    {
        return std::nullopt;
    }
    const auto x = boundedProduct({2, p.n, p.c, p.di, p.hi, p.wi});
    const auto y = boundedProduct({2, p.n, p.k, p.dout, p.ho, p.wo});
    // A filter plane is a channel of its own.
    const auto channels = p.c * s.filterPlanes;
    const auto w = boundedProduct({2, p.k, channels, s.taps()});
    constexpr int64_t BYTES_MAX = conv_aot::I32_MAX - 64;
    if(!x || !y || !w || std::max({*x, *y, *w}) > BYTES_MAX)
    {
        return std::nullopt;
    }
    // The activations as images of rows (IgwSpec.view).
    const auto xPlane = p.hi * p.wi;
    const auto yPlane = p.ho * p.wo;
    const auto images = depth ? 1 : p.dout;
    const auto rowsIn = depth ? p.di : p.hi;
    const auto rowsOut = depth ? p.dout : p.ho;
    const auto lineIn = depth ? xPlane : p.wi;
    const auto lineOut = depth ? yPlane : p.wo;
    const auto rowTiles = ceilDiv(rowsOut, s.rows);
    const auto columnTiles = ceilDiv(lineOut, s.pixels);
    const auto lastPixel = (columnTiles - 1) * s.pixels;
    if(lastPixel > 0 && (lastPixel - 1) * s.strideColumn + s.filterColumns / 2 >= lineIn)
    {
        return std::nullopt;
    }
    // A row's tiles must not reach the element past the end of an odd X (igw_reason).
    if(s.filterColumns * s.strideColumn == 1 && (*x / 2) % 2 == 1
       && columnTiles * s.pixels > 2 * lineIn)
    {
        return std::nullopt;
    }
    const auto tiles = p.n * images * rowTiles * columnTiles;
    // A choice, not a limit of the kernel: from a tile per chiplet on, a split instance spreads
    // the reduction and is the faster one.
    if(match.computeUnits != GFX942_COMPUTE_UNITS && !s.split && s.depth()
       && s.rows * s.pixels > SINGLE_TILE_K && tiles >= CHIPLETS)
    {
        return std::nullopt;
    }
    const auto gridN = ceilDiv(p.k, s.tileN);
    const auto gridM = ceilDiv(channels, s.channels);
    const auto outputs = gridN * gridM;
    int64_t pieces = 1;
    if(s.split)
    {
        if(tiles < CHIPLETS)
        {
            return std::nullopt;
        }
        pieces
            = CHIPLETS * std::min(piecesPerChiplet(outputs, match.computeUnits), tiles / CHIPLETS);
    }
    Plan result;
    result.conv = {{gridN, gridM, pieces}, s.blockThreads()};
    // The kernel numbers its workgroups and scales a piece by the tiles, in 32 bits.
    if(!conv_aot::gridFits(result.conv.grid, result.conv.block, conv_aot::I32_MAX)
       || !boundedProduct({pieces + 1, tiles}))
    {
        return std::nullopt;
    }
    result.bytes = {*x, *y, *w};
    const auto elements = *w / 2;
    if(s.split)
    {
        const auto partials = boundedProduct({4, elements, pieces});
        if(!partials || *partials > BYTES_MAX)
        {
            return std::nullopt;
        }
        result.workspaceBytes = *partials;
        result.fold
            = {{ceilDiv(elements, FOLD_RUN * (s.foldThreads / s.foldWays)), 1, 1}, s.foldThreads};
    }
    const auto i32 = [](int64_t v) { return static_cast<int32_t>(v); };
    result.foldArgs = {i32(elements), i32(pieces)};
    const std::array<int64_t, 6> divisors{images, rowTiles, columnTiles, pieces, gridN, outputs};
    // The reads' ranges end on a whole dword (igw_arg_values).
    result.args = {i32(ceilDiv(*x, 4) * 4),
                   i32(ceilDiv(*y, 4) * 4),
                   i32(s.split ? result.workspaceBytes : *w),
                   i32(channels),
                   i32(p.k),
                   i32(p.c * p.di * xPlane),
                   i32(depth ? 0 : p.strideD * xPlane),
                   i32(p.di * xPlane),
                   i32(lineIn),
                   i32(p.k * p.dout * yPlane),
                   i32(depth ? 0 : yPlane),
                   i32(p.dout * yPlane),
                   i32(lineOut),
                   i32(p.n),
                   i32(rowsIn),
                   i32(rowsOut),
                   i32(lineIn),
                   i32(lineOut),
                   i32(tiles),
                   i32(images),
                   i32(rowTiles),
                   i32(columnTiles),
                   i32(pieces),
                   i32(gridN),
                   i32(gridM)};
    auto next = result.args.begin() + 25;
    for(const auto divisor : divisors)
    {
        const auto magic = conv_aot::magicDivision(divisor);
        if(!magic)
        {
            return std::nullopt;
        }
        *next++ = magic->multiplier;
        *next++ = magic->shift;
    }
    // Rounds of one workgroup per compute unit; each K tile costs its MFMAs and a fixed part.
    const auto atomK = s.atomM == 32 ? 16 : 32;
    const auto rowsM = ceilDiv(s.channels * s.taps(), s.warpM * s.atomM);
    const auto cycles = rowsM * (s.tileN / (s.warpN * s.atomM)) * (s.rows * s.pixels / atomK)
                        * (s.atomM == 32 ? 64 : 32);
    result.cost = static_cast<double>(ceilDiv(outputs * pieces, match.computeUnits))
                      * static_cast<double>(ceilDiv(tiles, pieces) * (cycles + 400) + 3000)
                  + (s.split ? 9000.0 : 0.0);
    return result;
}

/// The fallback rank of a kernel that serves the graph, in (2, 3): above every plan of the
/// folded 2-D problem, which adds layout copies; the cheaper plan first.
inline double score(const Plan& launches)
{
    return 2.0 + 1.0 / (1.0 + launches.cost / 1.0e5);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_igw3d
