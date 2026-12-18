// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/wrw/JitkcConvWrw.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvWrw.cpp
 * @brief jitkc:conv_wrw (JitkcConvWrw.hpp): its spec for the shared jitkc convolution engine. JIT
 *        only; the descriptors come from the kernel's hkp_engine.cmake.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

struct Wrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    /// Every well-formed graph of the direction: each UKD's descriptor (constraints and
    /// applicability) states the layouts, channel counts and extents its config serves.
    static std::string admits(const ConvProblem& /*problem*/, const MatchContext& /*context*/)
    {
        return {};
    }

    /// The share of the launched channel tile that is real work; matrix atoms ahead of FMA tiles,
    /// and the accuracy floor (loop 10) after every other loop (the original's priority -10000).
    static double score(const ConvProblem& problem,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        try
        {
            const int64_t tile = kernel.getIntMetadata("tile");
            const int64_t bk = tile / 1000000000;
            const int64_t bc = tile / 1000000 % 1000;
            if(bk < 1 || bc < 1 || problem.groups < 1)
            {
                return -1.0;
            }
            const int64_t kg = problem.k / problem.groups;
            const int64_t cg = problem.c / problem.groups;
            const double used = static_cast<double>(kg * cg)
                                / static_cast<double>(divUp(kg, bk) * bk * divUp(cg, bc) * bc);
            if(kernel.getIntMetadata("loop") == WRW_LOOP_ACCURATE)
            {
                return 0.5 * used;
            }
            return 1.0 + used + (kernel.getStringMetadata("atom") != "fma" ? 2.0 : 0.0);
        }
        catch(const std::exception&)
        {
            return -1.0;
        }
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        return wrwPlan(problem, kernel, device_units::dispatchUnits(context.deviceProperties));
    }
};

/// The TF32-class sibling (the original's CONV_WRW_TF32): f32 graphs on conv_wrw's bf16 loops over
/// three bf16 copies of x and dy (numerical note tensor_core). Registered after conv_wrw.
struct WrwTf32 : Wrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_wrw_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_wrw_tf32";

    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return problem.dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT
                   ? std::string()
                   : std::string("three-bf16 serves f32 graphs only");
    }
};

} // namespace

bool wrwIsTf32(const KernelDefinition& kernel)
{
    const auto math = kernel.tryGetMetadata("math");
    const auto* value = math.has_value() ? std::get_if<std::string>(&*math) : nullptr;
    return value != nullptr && *value == "bf16x3";
}

int64_t wrwSplitsWanted(int64_t blocksXY,
                        int64_t blocksPerUnit,
                        int64_t steps,
                        int64_t partialElems,
                        int64_t dispatchUnits,
                        int64_t partialBytes)
{
    const int64_t units = std::max<int64_t>(dispatchUnits, 1);
    const int64_t blocks = std::max<int64_t>(blocksXY, 1);
    int64_t wanted = divUp(units * std::max<int64_t>(blocksPerUnit, 1), blocks);
    wanted = std::min({wanted, std::max<int64_t>(1, steps / 4), WRW_MAX_SPLITS});
    const int64_t maxSplits = WRW_MAX_WORKSPACE_BYTES / std::max<int64_t>(partialBytes, 1)
                              / std::max<int64_t>(partialElems, 1);
    wanted = std::max<int64_t>(1, std::min(wanted, maxSplits));
    // Whole rounds of blocks over the units: of wanted / 2 .. wanted splits, the one whose grid
    // leaves the least of its last round idle (the most splits on a tie).
    int64_t best = wanted;
    double bestUse = -1;
    for(int64_t s = wanted; s >= std::max({int64_t{1}, wanted / 2, wanted - 64}); --s)
    {
        const double work = static_cast<double>(blocks) * static_cast<double>(s);
        const double rounds = std::ceil(work / static_cast<double>(units));
        const double use = work / (rounds * static_cast<double>(units));
        if(use > bestUse + 1e-9)
        {
            best = s;
            bestUse = use;
        }
    }
    return best;
}

WrwRingTrack wrwRingTrack(int64_t ho, int64_t dh, int64_t filterRows)
{
    const WrwRingTrack uniform{divUp(ho, dh) + filterRows - 1, dh};
    // Classes past the output height have no dy row (lengths of three values).
    if(dh > ho)
    {
        return uniform;
    }
    const auto lenOf = [&](int64_t rho) -> int64_t {
        const int64_t rows = rho < ho ? divUp(ho - rho, dh) : 0;
        return rows > 0 ? rows + filterRows - 1 : 0;
    };
    WrwRingTrack track{lenOf(0), 0};
    while(track.longClasses < dh && lenOf(track.longClasses) == track.len)
    {
        ++track.longClasses;
    }
    for(int64_t rho = track.longClasses; rho < dh; ++rho)
    {
        if(lenOf(rho) != track.len - 1)
        {
            return uniform;
        }
    }
    if(track.len < 1 || (track.longClasses < dh && track.len < 2) || track.len > uniform.len)
    {
        return uniform;
    }
    return track;
}

WrwReduceTile
    wrwReduceTileFor(int64_t groups, int64_t kg, int64_t cg, int64_t taps, int64_t dispatchUnits)
{
    WrwReduceTile t;
    const int64_t ldsChannels = WRW_REDUCE_TILE_FLOATS / std::max<int64_t>(taps, 1) / 4 * 4;
    int64_t tileC = std::min({divUp(cg, 4) * 4, WRW_REDUCE_TILE_MAX_CHANNELS, ldsChannels});
    if(tileC < 4 || groups < 1 || kg < 1)
    {
        return t;
    }
    const int64_t wanted = WRW_REDUCE_TILE_BLOCKS_PER_UNIT * std::max<int64_t>(dispatchUnits, 1);
    const auto blocksAt
        = [&](int64_t k, int64_t c) { return groups * divUp(kg, k) * divUp(cg, c); };
    while(tileC > WRW_REDUCE_TILE_MIN_CHANNELS && blocksAt(1, tileC) < wanted)
    {
        tileC = std::max(WRW_REDUCE_TILE_MIN_CHANNELS, tileC / 2 / 4 * 4);
    }
    int64_t tileK = 1;
    for(int64_t k = WRW_REDUCE_TILE_MAX_K; k > 1; k /= 2)
    {
        if(k * tileC * taps <= WRW_REDUCE_TILE_FLOATS && blocksAt(k, tileC) >= wanted)
        {
            tileK = k;
            break;
        }
    }
    tileK = std::min(tileK, kg);
    t.tileK = tileK;
    t.tileC = tileC;
    t.tilesK = divUp(kg, tileK);
    t.tilesC = divUp(cg, tileC);
    t.blocks = blocksAt(tileK, tileC);
    return t;
}

WrwDirectPlan wrwDirectPlan(int64_t tiles,
                            int64_t planes,
                            int64_t rows,
                            int64_t colBlocks,
                            int64_t filterRows,
                            int64_t partialBytes,
                            int64_t dispatchUnits,
                            int64_t tileMacs)
{
    tiles = std::max<int64_t>(tiles, 1);
    const int64_t units = std::max<int64_t>(dispatchUnits, 1);
    // A tile's row at ~6.25 TFLOP/s a unit (gfx950); partials at ~4 TB/s written and read.
    const double rowUs = 2.0 * static_cast<double>(tileMacs) / 6.25e6;
    const double splitUs = 2.0 * static_cast<double>(partialBytes) / 4e6;
    const int64_t walk = tiles * 2 <= units ? 0 : 1;
    WrwDirectPlan best;
    double bestCost = 0;
    for(int64_t segs = 1; segs <= 64; ++segs)
    {
        if(segs > 1 && divUp(rows, segs) < 4)
        {
            break;
        }
        WrwDirectPlan p;
        p.segs = segs;
        p.segRows = divUp(rows, segs);
        p.walk = walk;
        p.items = planes * segs * colBlocks;
        int64_t busiest = 0;
        if(walk == 0)
        {
            const int64_t wanted = std::min(std::max<int64_t>(1, units / tiles), p.items);
            p.per = divUp(p.items, wanted);
            p.splits = divUp(p.items, p.per);
            p.grid = tiles * p.splits;
            busiest = divUp(tiles * p.splits, units) * p.per;
        }
        else
        {
            p.per = divUp(tiles * p.items, units);
            p.splits = 1;
            // A tile's pieces depend on where its first unit falls in a run, which repeats with
            // period per.
            for(int64_t t = 0; t < std::min(tiles, p.per); ++t)
            {
                const int64_t first = t * p.items / p.per;
                const int64_t last = (t * p.items + p.items - 1) / p.per;
                p.splits = std::max(p.splits, last - first + 1);
            }
            p.grid = divUp(tiles * p.items, p.per);
            busiest = p.per;
        }
        const double cost
            = static_cast<double>(busiest) * static_cast<double>(p.segRows + filterRows + 1) * rowUs
              + static_cast<double>(p.splits) * splitUs;
        if(segs == 1 || cost < bestCost)
        {
            best = p;
            bestCost = cost;
        }
    }
    return best;
}

int64_t wrwDeepReduceQuads(int64_t quads, int64_t dispatchUnits)
{
    int64_t perBlock = WRW_REDUCE_DEEP_MAX_QUADS;
    while(perBlock > 16 && divUp(quads, perBlock) < 2 * std::max<int64_t>(dispatchUnits, 1))
    {
        perBlock /= 2;
    }
    return perBlock;
}

namespace
{

/// True when @p strides pack (n, channels, d, h, w) of these extents channels-first; an axis of
/// extent 1 takes any stride.
bool packedChannelsFirst(const Strides& strides,
                         int64_t n,
                         int64_t channels,
                         const Spatial& spatial)
{
    const std::array<int64_t, TENSOR_DIMS> extents{n, channels, spatial[0], spatial[1], spatial[2]};
    int64_t expected = 1;
    for(size_t axis = TENSOR_DIMS; axis-- > 0;)
    {
        if(extents.at(axis) != 1 && strides.at(axis) != expected)
        {
            return false;
        }
        const auto next = pack_features::checkedMultiply(expected, extents.at(axis));
        if(!next.has_value())
        {
            return false;
        }
        expected = *next;
    }
    return true;
}

/// True when @p strides pack (n, channels, d, h, w) of these extents channels-last (n, d, h, w, c); an axis of
/// extent 1 takes any stride.
bool packedChannelsLast(const Strides& strides, int64_t n, int64_t channels, const Spatial& spatial)
{
    // (n, d, h, w, c) innermost last: tensor axes 0, 2, 3, 4, 1.
    const std::array<size_t, TENSOR_DIMS> order{0, 2, 3, 4, 1};
    const std::array<int64_t, TENSOR_DIMS> extents{n, channels, spatial[0], spatial[1], spatial[2]};
    int64_t expected = 1;
    for(size_t i = TENSOR_DIMS; i-- > 0;)
    {
        const size_t axis = order.at(i);
        if(extents.at(axis) != 1 && strides.at(axis) != expected)
        {
            return false;
        }
        const auto next = pack_features::checkedMultiply(expected, extents.at(axis));
        if(!next.has_value())
        {
            return false;
        }
        expected = *next;
    }
    return true;
}

} // namespace

std::optional<WrwFold> wrwFoldOf(const ConvProblem& problem)
{
    constexpr int64_t INT_LIMIT = 2147483647;
    const int64_t s = problem.stride[2];
    const int64_t width = problem.in[2];
    const int64_t filterW = problem.filter[2];
    const int64_t pad = problem.prePadding[2];
    const bool channelsFirst
        = packedChannelsFirst(problem.xStrides, problem.n, problem.c, problem.in)
          && packedChannelsFirst(problem.yStrides, problem.n, problem.k, problem.out);
    const bool channelsLast
        = packedChannelsLast(problem.xStrides, problem.n, problem.c, problem.in)
          && packedChannelsLast(problem.yStrides, problem.n, problem.k, problem.out);
    const bool staged = channelsFirst;
    if(s < 2 || filterW % s != 0 || problem.dilation[2] != 1 || problem.groups != 1 || pad < 0
       || !(channelsFirst || channelsLast) || (!staged && width % s != 0))
    {
        return std::nullopt;
    }
    // Staged: shifted by the padding's phase, exactly S / s taps. In place: ceil-padded.
    const int64_t shift = staged ? pad % s : 0;
    const int64_t reach = staged ? divUp(width + shift, s) : width / s;
    const int64_t pre = staged ? (pad - shift) / s : divUp(pad, s);
    const int64_t fw = staged ? filterW / s : divUp(filterW - pad, s) + pre;
    const auto channels = pack_features::checkedMultiply(problem.c, s);
    // The folded output width is dy's: reach + pre + post - fw + 1 with a padding past the end of at least 0
    // (every dy position's window starts inside the folded row's reach).
    const int64_t post = problem.out[2] - reach - pre + fw - 1;
    // The staged rows are whole 16-byte vectors (conv_wrw_fold_x's stores); the extra positions are zero and no dy
    // position reads them.
    const int64_t vector
        = problem.dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT ? 4 : 8;
    const int64_t u = staged ? divUp(reach, vector) * vector : reach;
    if(!channels.has_value() || *channels > INT_LIMIT || reach < 1 || fw < 1 || post < 0
       || u > INT_LIMIT)
    {
        return std::nullopt;
    }
    WrwFold fold;
    fold.staged = staged;
    fold.s = s;
    fold.shift = shift;
    fold.fw = fw;
    fold.pre = pre;
    fold.pad = pad - shift;
    ConvProblem& v = fold.view;
    v = problem;
    v.c = *channels;
    v.in[2] = u;
    v.filter[2] = fw;
    v.stride[2] = 1;
    v.prePadding[2] = pre;
    v.postPadding[2] = post;
    v.dilation[2] = 1;
    v.flipFilter = false;
    if(staged)
    {
        // The staged x': packed N (C s) D H U.
        const auto plane = pack_features::checkedProduct({problem.in[0], problem.in[1], u});
        const auto image
            = plane.has_value() ? pack_features::checkedMultiply(*plane, *channels) : std::nullopt;
        const auto bytes = image.has_value()
                               ? pack_features::checkedProduct(
                                     {problem.n, *image, vector == 4 ? int64_t{4} : int64_t{2}})
                               : std::nullopt;
        if(!bytes.has_value())
        {
            return std::nullopt;
        }
        v.xStrides = {*image, *plane, problem.in[1] * u, u, 1};
        fold.stagedBytes = *bytes;
    }
    else
    {
        // Channels-last x in place: position u s + j of channel c is channel j C + c of position u, so only the
        // width stride changes (s C elements a folded position).
        v.xStrides[1] = 1;
        v.xStrides[4] = *channels;
    }
    return fold;
}

std::optional<WrwFold> wrwFoldFor(const ConvProblem& problem, const KernelDefinition& kernel)
{
    if(problem.stride[2] < 2 || wrwIsTf32(kernel))
    {
        return std::nullopt;
    }
    try
    {
        const int64_t loop = kernel.getIntMetadata("loop");
        // The direct loop (5) never folds: a folded problem can take its 3x3 class, but its walk is not measured
        // or tested on one; the unit-stride row loops serve the fold.
        if(loop < WRW_LOOP_ROWS || loop >= WRW_LOOP_GENERIC || loop == WRW_LOOP_DIRECT
           || kernel.getIntMetadata("sw") != 1)
        {
            return std::nullopt;
        }
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
    return wrwFoldOf(problem);
}

namespace
{

/// The pointwise one-row view of @p problem for the UKD's loop (wrwLaunchProblem without the TF32
/// batch).
ConvProblem wrwRowView(const ConvProblem& problem, const KernelDefinition& kernel)
{
    try
    {
        const int64_t loop = kernel.getIntMetadata("loop");
        if(loop < WRW_LOOP_ROWS || loop >= WRW_LOOP_GENERIC)
        {
            return problem;
        }
    }
    catch(const std::exception&)
    {
        return problem;
    }
    bool pointwise = problem.in[0] * problem.in[1] > 1;
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        pointwise = pointwise && problem.filter.at(axis) == 1 && problem.stride.at(axis) == 1
                    && problem.prePadding.at(axis) == 0 && problem.postPadding.at(axis) == 0
                    && problem.in.at(axis) == problem.out.at(axis);
    }
    const auto plane = pack_features::checkedProduct({problem.in[0], problem.in[1], problem.in[2]});
    if(!pointwise || !plane.has_value() || *plane > WRW_POINTWISE_ROW_LIMIT
       || !packedChannelsFirst(problem.xStrides, problem.n, problem.c, problem.in)
       || !packedChannelsFirst(problem.yStrides, problem.n, problem.k, problem.out))
    {
        return problem;
    }
    ConvProblem row = problem;
    row.in = {1, 1, *plane};
    row.out = {1, 1, *plane};
    row.dilation = {1, 1, 1};
    // Packed channels-first strides of the one-row planes (n, c, d, h, w).
    row.xStrides[2] = row.xStrides[3] = *plane;
    row.yStrides[2] = row.yStrides[3] = *plane;
    return row;
}

} // namespace

ConvProblem wrwLaunchProblem(const ConvProblem& problem, const KernelDefinition& kernel)
{
    // A width-folded UKD runs the folded problem (never the TF32 sibling: wrwFoldFor declines it).
    if(const auto fold = wrwFoldFor(problem, kernel))
    {
        return fold->view;
    }
    ConvProblem view = wrwRowView(problem, kernel);
    if(wrwIsTf32(kernel))
    {
        // The three bf16 copies, images outermost (conv_tf32_split): 3 N images of the graph's
        // packed strides. A batch past 64 bits stays as it is; the descriptor's i32 N declines it.
        const auto images = pack_features::checkedMultiply(problem.n, 3);
        view.n = images.has_value() ? *images : problem.n;
    }
    return view;
}

std::optional<WrwPlanShape> wrwPlanShape(const ConvProblem& graphProblem,
                                         const KernelDefinition& kernel,
                                         int64_t dispatchUnits)
{
    try
    {
        const ConvProblem problem = wrwLaunchProblem(graphProblem, kernel);
        const int64_t loop = kernel.getIntMetadata("loop");
        const int64_t tile = kernel.getIntMetadata("tile");
        const int64_t taps = kernel.getIntMetadata("taps");
        const int64_t flat = kernel.getIntMetadata("flat");
        const int64_t bk = tile / 1000000000;
        const int64_t bc = tile / 1000000 % 1000;
        const int64_t wk = tile / 100000 % 10;
        const int64_t wc = tile / 10000 % 10;
        const int64_t bq = tile % 10000;
        if(bk < 1 || bc < 1 || bq < 1 || taps < 1 || problem.groups < 1
           || (loop != WRW_LOOP_ROWS && loop != WRW_LOOP_RING && loop != WRW_LOOP_RING_FMA
               && loop != WRW_LOOP_ROWS_FMA && loop != WRW_LOOP_ROWS_SMALLC
               && loop != WRW_LOOP_ROWS_PACKED && loop != WRW_LOOP_GENERIC
               && loop != WRW_LOOP_SMALL_K && loop != WRW_LOOP_ACCURATE
               && loop != WRW_LOOP_TAP_TILED && loop != WRW_LOOP_DIRECT))
        {
            return std::nullopt;
        }
        const int64_t kg = problem.k / problem.groups;
        const int64_t cg = problem.c / problem.groups;
        const auto filterTaps = pack_features::checkedProduct(
            {problem.filter[0], problem.filter[1], problem.filter[2]});
        const auto rows
            = pack_features::checkedProduct({problem.n, problem.out[0], problem.out[1]});
        const auto partial
            = filterTaps.has_value()
                  ? pack_features::checkedProduct({problem.groups, *filterTaps, kg, cg})
                  : std::nullopt;
        if(!filterTaps.has_value() || !rows.has_value() || !partial.has_value())
        {
            return std::nullopt;
        }
        WrwPlanShape shape;
        if(loop == WRW_LOOP_DIRECT)
        {
            // The direct loop: a persistent grid over (channel tile, item) units (wrwDirectPlan);
            // steps are a tile's items, stepsPerSplit the items (cells) or units (stream) of a
            // piece; the kernel's tlen / tlong carry the pieces and the walk.
            const int64_t s = kernel.getIntMetadata("s");
            const auto tiles = pack_features::checkedProduct(
                {problem.groups, problem.filter[0], divUp(cg, bc), divUp(kg, bk)});
            const auto planes = pack_features::checkedMultiply(problem.n, problem.out[0]);
            if(!tiles.has_value() || !planes.has_value() || *partial > WRW_MAX_WORKSPACE_BYTES / 4)
            {
                return std::nullopt;
            }
            const auto direct = wrwDirectPlan(*tiles,
                                              *planes,
                                              problem.in[1],
                                              divUp(problem.out[2], 32),
                                              problem.filter[1],
                                              *partial * 4,
                                              dispatchUnits,
                                              bc * bk * s * taps * 32);
            const auto units = pack_features::checkedMultiply(*tiles, direct.items);
            const auto bytes = pack_features::checkedProduct({direct.splits, *partial, 4});
            if(!units.has_value() || direct.items < 1 || !bytes.has_value()
               || *bytes > WRW_MAX_WORKSPACE_BYTES)
            {
                return std::nullopt;
            }
            shape.steps = direct.items;
            shape.blocksXY = *tiles;
            shape.partialElems = *partial;
            shape.splits = direct.splits;
            shape.stepsPerSplit = direct.per;
            shape.trackLen = direct.splits;
            shape.trackLong = direct.walk;
            shape.segs = direct.segs;
            shape.segRows = direct.segRows;
            return shape;
        }
        std::optional<int64_t> steps;
        std::optional<int64_t> blocks;
        int64_t blocksPerUnit = WRW_GENERIC_BLOCKS_PER_UNIT;
        // Blocks a unit for the matrix-core row loops (the original ships 1 and 2 and autotunes; one
        // value here): 1 for blocks of 512 threads or more, else 2.
        const int64_t wave
            = std::string_view(kernel.getStringMetadata("atom")).substr(0, 4) == "wmma" ? 32 : 64;
        const int64_t rowBlocksPerUnit = wk * wc * wave >= 512 ? 1 : 2;
        if(loop == WRW_LOOP_ROWS_PACKED)
        {
            // Packed rows: segRows output rows of wv = wo + (s - 1) dw / sw columns a step, at
            // least two (narrow outputs only; the descriptor's applicability checks the same).
            const int64_t s = kernel.getIntMetadata("s");
            const int64_t sw = kernel.getIntMetadata("sw");
            const int64_t dw = kernel.getIntMetadata("dw");
            if(sw < 1)
            {
                return std::nullopt;
            }
            shape.segs = problem.out[2] + (s - 1) * dw / sw;
            if(shape.segs < 1 || 2 * shape.segs > bq)
            {
                return std::nullopt;
            }
            shape.segRows = bq / shape.segs;
            steps = pack_features::checkedProduct(
                {problem.n, problem.out[0], divUp(problem.out[1], shape.segRows)});
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk),
                 divUp(cg, bc),
                 problem.groups,
                 divUp(problem.filter[0] * problem.filter[1], taps)});
            blocksPerUnit = rowBlocksPerUnit;
        }
        else if(loop == WRW_LOOP_ROWS || loop == WRW_LOOP_ROWS_SMALLC)
        {
            // Matrix-core output rows (and their small-C form): `taps` flattened (depth, height)
            // filter rows a grid row.
            steps = pack_features::checkedMultiply(*rows, divUp(problem.out[2], bq));
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk),
                 divUp(cg, bc),
                 problem.groups,
                 divUp(problem.filter[0] * problem.filter[1], taps)});
            blocksPerUnit = rowBlocksPerUnit;
            if(loop == WRW_LOOP_ROWS_SMALLC && wave == 64 && wk * wc * wave <= 128)
            {
                // Small-C rows on one- and two-wave tiles of 64 lanes: 4 blocks a unit (8 waves a
                // CU). The original ships these tiles at 2 and 4 and autotunes; on gfx950 its
                // winner was 4 on every such graph, and this planner's 2 took 1.3-1.9x its time
                // with the same tile and registers (half the splits on grids of a few hundred
                // blocks of 2 waves).
                blocksPerUnit = WRW_SMALLC_SMALL_TILE_BLOCKS_PER_UNIT;
            }
        }
        else if(loop == WRW_LOOP_RING_FMA)
        {
            // The FMA ring: unit height stride, one grid row per (group, depth tap).
            const auto track = wrwRingTrack(problem.out[1], problem.dilation[1], problem.filter[1]);
            shape.trackLen = track.len;
            shape.trackLong = track.longClasses;
            const int64_t perClass
                = track.longClasses * track.len
                  + (problem.dilation[1] - track.longClasses) * std::max<int64_t>(track.len - 1, 0);
            steps = pack_features::checkedProduct(
                {problem.n, problem.out[0], divUp(problem.out[2], bq), perClass});
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk), divUp(cg, bc), problem.groups, problem.filter[0]});
        }
        else if(loop == WRW_LOOP_ROWS_FMA)
        {
            // FMA output rows: `taps` flattened (depth, height) filter rows a grid row; past 176
            // accumulators a thread (the tile's tk x tc, here wk x wc, of each tap) a block takes a
            // share of the filter columns (the descriptor's sg4 / sgroups at a 256-VGPR budget; the
            // grid itself is the descriptor's, so a smaller budget only changes this estimate).
            const int64_t s = kernel.getIntMetadata("s");
            const int64_t acc = wk * wc * taps * s;
            const int64_t columns = acc > 176 ? divUp(s, divUp(acc, 128)) : s;
            steps = pack_features::checkedMultiply(*rows, divUp(problem.out[2], bq));
            blocks
                = pack_features::checkedProduct({divUp(kg, bk),
                                                 divUp(cg, bc),
                                                 problem.groups,
                                                 divUp(problem.filter[0] * problem.filter[1], taps),
                                                 divUp(s, columns)});
        }
        else if(loop == WRW_LOOP_RING)
        {
            // One grid row per (group, depth tap, height phase); tracks of the dy rows per class.
            const bool phased = problem.stride[1] > 1;
            const int64_t phases = phased ? problem.stride[1] : 1;
            const int64_t dh = phased ? 1 : problem.dilation[1];
            const auto track
                = phased ? WrwRingTrack{problem.out[1] + taps - 1, 1}
                         : wrwRingTrack(problem.out[1], problem.dilation[1], problem.filter[1]);
            shape.trackLen = track.len;
            shape.trackLong = track.longClasses;
            const int64_t perClass
                = track.longClasses * track.len
                  + (dh - track.longClasses) * std::max<int64_t>(track.len - 1, 0);
            steps = pack_features::checkedProduct(
                {problem.n, problem.out[0], divUp(problem.out[2], bq), perClass});
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk), divUp(cg, bc), problem.groups, problem.filter[0], phases});
            // 2 blocks a unit for every ring tile: on gfx942 the 512-thread tiles at 1 (the
            // original's rule off gfx942 / gfx950, where it autotunes 1 / 2 / 4) ran 1.03-1.45x
            // the best of 1 / 2 / 4 on every measured shape, 2 within 5% of 4 (main + reduce).
            blocksPerUnit = WRW_RING_BLOCKS_PER_UNIT;
            if(wrwIsTf32(kernel) && wave == 64 && wk * wc * wave >= 512)
            {
                // The TF32-class ring's 8-wave CDNA tiles: 1, as the original's three-bf16 catalog
                // ships them. They hold one block a CU, so 2 a unit doubled the splits, partials and
                // reduce reads for no more resident waves (gfx950, 128 x 64 x 64 on a 16 x
                // 256-channel 40 x 40 layer: 63 splits of 32 steps against 32 of 63; 1 a unit ran
                // 1.15x). Its 4-wave tiles hold two a CU and keep 2: at 1 they ran 0.71-0.73x.
                blocksPerUnit = WRW_TF32_RING_BLOCKS_PER_UNIT;
            }
        }
        else if(loop == WRW_LOOP_TAP_TILED)
        {
            // Tap-tiled: flattened positions; the N axis the (tap, input channel) columns, one grid
            // row a group.
            const auto positions = pack_features::checkedMultiply(*rows, problem.out[2]);
            const auto columns = pack_features::checkedMultiply(*filterTaps, cg);
            steps = positions.has_value() ? std::optional<int64_t>(divUp(*positions, bq))
                                          : std::nullopt;
            blocks = columns.has_value() ? pack_features::checkedProduct(
                                               {divUp(kg, bk), divUp(*columns, bc), problem.groups})
                                         : std::nullopt;
        }
        else if(flat >= 1)
        {
            // Flattened positions (flat 1, and its gfx942 ping-pong flat 2: one tap a block; the small-K
            // loop 9 and the accuracy floor, loop 10, walk the same steps).
            const auto positions = pack_features::checkedMultiply(*rows, problem.out[2]);
            steps = positions.has_value() ? std::optional<int64_t>(divUp(*positions, bq))
                                          : std::nullopt;
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk), divUp(cg, bc), problem.groups, divUp(*filterTaps, taps)});
            if(flat == 2)
            {
                // The ping-pong's 8-wave tiles at 1 block a unit: 2 ran up to 2.48x (the extra
                // splits' partials and reduce; at 1 a small problem is one split, dw written
                // directly).
                blocksPerUnit = WRW_FLAT_PP_BLOCKS_PER_UNIT;
            }
        }
        else
        {
            steps = pack_features::checkedMultiply(*rows, divUp(problem.out[2], bq));
            blocks = pack_features::checkedProduct(
                {divUp(kg, bk), divUp(cg, bc), problem.groups, divUp(*filterTaps, taps)});
        }
        if(!steps.has_value() || *steps < 1 || !blocks.has_value())
        {
            return std::nullopt;
        }
        shape.steps = *steps;
        shape.blocksXY = *blocks;
        shape.partialElems = *partial;
        // The accuracy floor's partials are f64: the 1 GiB cap holds half as many.
        shape.partialBytes = loop == WRW_LOOP_ACCURATE ? 8 : 4;
        int64_t wanted = wrwSplitsWanted(shape.blocksXY,
                                         blocksPerUnit,
                                         shape.steps,
                                         shape.partialElems,
                                         dispatchUnits,
                                         shape.partialBytes);
        if(loop == WRW_LOOP_RING && blocksPerUnit > 1
           && divUp(shape.steps, wanted) < WRW_RING_MIN_STEPS_PER_REPLAY * (taps - 1))
        {
            // Short splits: a split that starts inside a track replays up to taps - 1 rows, and every
            // split writes one partial slab the reduce reads back. Below 8 steps a replayed row, one
            // block a unit (the original's autotuned choice on such grids: a one-block 3x3 grid ran
            // 595 splits of 14 steps at 2, with twice the partials and 10% more loads).
            wanted = wrwSplitsWanted(shape.blocksXY,
                                     1,
                                     shape.steps,
                                     shape.partialElems,
                                     dispatchUnits,
                                     shape.partialBytes);
        }
        shape.stepsPerSplit = divUp(shape.steps, wanted);
        shape.splits = divUp(shape.steps, shape.stepsPerSplit);
        return shape;
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
}

namespace
{

/// The plan of a width-folded UKD (wrwFoldFor): channels-first x staged by conv_wrw_fold_x into "folded_x", the main
/// launch @p mainLaunch on the folded problem writing f32 partials at every split count (a folded tap is no dw tap,
/// so the kernel never stores dw), then conv_wrw_reduce_fold writing each folded element to its dw tap (the
/// original's ConvWrwFoldX / ConvWrwReduceFold).
ConvPlan wrwFoldPlan(const ConvProblem& problem,
                     const WrwFold& fold,
                     const WrwPlanShape& shape,
                     ConvLaunch mainLaunch,
                     int64_t dispatchUnits)
{
    ConvPlan plan;
    const auto bytes
        = pack_features::checkedProduct({shape.splits, shape.partialElems, shape.partialBytes});
    if(!bytes.has_value())
    {
        return plan;
    }
    const auto& f = fold.view;
    const auto& ws = problem.wStrides;
    const int64_t taps = f.filter[0] * f.filter[1] * f.filter[2];
    const int64_t quads = taps * f.k * divUp(f.c, 4);
    ConvLaunch reduce;
    reduce.label = "reduce";
    reduce.auxiliary = "conv_wrw_reduce_fold";
    reduce.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))},
                    {"quads", wrwDeepReduceQuads(quads, dispatchUnits)}};
    reduce.pointers = {{"partial", {}, "partials"}, {"grad_w", ConvOperand::W, {}}};
    reduce.ints = {{"kg", f.k},
                   {"cf", f.c},
                   {"C", problem.c},
                   {"T", problem.filter[0]},
                   {"R", problem.filter[1]},
                   {"S", problem.filter[2]},
                   {"fw", fold.fw},
                   {"fs", fold.s},
                   {"pre", fold.pre},
                   {"pad", fold.pad},
                   {"flip", problem.flipFilter ? 1 : 0},
                   {"splits", shape.splits},
                   {"slab", shape.partialElems},
                   {"w_sk", ws[0]},
                   {"w_sc", ws[1]},
                   {"w_sd", ws[2]},
                   {"w_sh", ws[3]},
                   {"w_sw", ws[4]}};
    mainLaunch.ints.emplace_back("direct", 0);
    mainLaunch.pointers = {{"x", ConvOperand::X, fold.staged ? "folded_x" : ""},
                           {"y", ConvOperand::Y, {}},
                           {"partial", {}, "partials"},
                           {"grad_w", ConvOperand::W, {}}};
    plan.workspace = {{"partials", *bytes}};
    if(!fold.staged)
    {
        plan.launches = {mainLaunch, reduce};
        return plan;
    }
    const auto rows
        = pack_features::checkedProduct({problem.n, problem.c, problem.in[0], problem.in[1]});
    if(!rows.has_value())
    {
        return {};
    }
    ConvLaunch stage;
    stage.label = "fold_x";
    stage.auxiliary = "conv_wrw_fold_x";
    stage.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))}};
    stage.pointers = {{"x", ConvOperand::X, {}}, {"xf", ConvOperand::X, "folded_x"}};
    stage.ints = {{"rows", *rows},
                  {"planes_c", problem.c * problem.in[0] * problem.in[1]},
                  {"W", problem.in[2]},
                  {"U", f.in[2]},
                  {"s", fold.s},
                  {"shift", fold.shift}};
    plan.workspace.push_back({"folded_x", fold.stagedBytes});
    plan.launches = {stage, mainLaunch, reduce};
    return plan;
}

/// The plan of conv_wrw's kernel on the graph's own x and dy (wrwPlan before the TF32 split).
ConvPlan wrwPlanOnOperands(const ConvProblem& problem,
                           const KernelDefinition& kernel,
                           int64_t dispatchUnits)
{
    ConvPlan plan;
    const auto shape = wrwPlanShape(problem, kernel, dispatchUnits);
    if(!shape.has_value())
    {
        return plan;
    }
    // dw as the logical [G][T][R][S][K/G][C/G] tensor through its strides (k = g K/G + k').
    const int64_t kg = problem.k / problem.groups;
    const int64_t cg = problem.c / problem.groups;
    const auto& ws = problem.wStrides;
    const std::vector<std::pair<std::string, int64_t>> dwStrides
        = {{"w_s1", ws[2]}, {"w_s2", ws[3]}, {"w_s3", ws[4]}, {"w_s4", ws[0]}, {"w_s5", ws[1]}};

    ConvLaunch mainLaunch;
    mainLaunch.label = "main";
    mainLaunch.ints
        = {{"sps", shape->stepsPerSplit}, {"tlen", shape->trackLen}, {"tlong", shape->trackLong}};
    mainLaunch.ints.insert(mainLaunch.ints.end(), dwStrides.begin(), dwStrides.end());
    mainLaunch.ints.emplace_back("segs", shape->segs);
    mainLaunch.ints.emplace_back("segrows", shape->segRows);
    // The one-row pointwise view (wrwLaunchProblem): its extents and strides where they differ
    // from the graph's (launch integers bind after the problem's).
    const ConvProblem view = wrwLaunchProblem(problem, kernel);
    forEachConvArg(view, [&](const char* name, int64_t value) {
        if(convArgValue(problem, name) != value)
        {
            mainLaunch.ints.emplace_back(name, value);
        }
    });
    if(const auto fold = wrwFoldFor(problem, kernel))
    {
        return wrwFoldPlan(problem, *fold, *shape, std::move(mainLaunch), dispatchUnits);
    }
    if(shape->splits == 1)
    {
        // One split: the main kernel writes dw itself, rounded once (the reduce of one split); no
        // workspace and no second launch. Its partial pointer is never written. (The accuracy floor
        // too: its f64 sum rounded once to f32 is what its reduce writes from one partial.)
        mainLaunch.pointers = {{"x", ConvOperand::X, {}},
                               {"y", ConvOperand::Y, {}},
                               {"partial", ConvOperand::W, {}},
                               {"grad_w", ConvOperand::W, {}}};
        mainLaunch.ints.emplace_back("direct", 1);
        plan.launches = {mainLaunch};
        return plan;
    }
    const auto bytes
        = pack_features::checkedProduct({shape->splits, shape->partialElems, shape->partialBytes});
    if(!bytes.has_value())
    {
        return plan;
    }
    plan.workspace = {{"partials", *bytes}};
    mainLaunch.pointers = {{"x", ConvOperand::X, {}},
                           {"y", ConvOperand::Y, {}},
                           {"partial", {}, "partials"},
                           {"grad_w", ConvOperand::W, {}}};
    mainLaunch.ints.emplace_back("direct", 0);

    const int64_t taps = problem.filter[0] * problem.filter[1] * problem.filter[2];
    if(kernel.getIntMetadata("loop") == WRW_LOOP_ACCURATE)
    {
        // The accuracy floor: its f64 partials summed in split order in f64, dw rounded once (the
        // original's ConvWrwAccurateReduce).
        ConvLaunch accurate;
        accurate.label = "reduce";
        accurate.auxiliary = "conv_wrw_reduce_accurate";
        accurate.pointers = {{"partial", {}, "partials"}, {"grad_w", ConvOperand::W, {}}};
        accurate.ints = {{"G", problem.groups},
                         {"kg", kg},
                         {"cg", cg},
                         {"T", problem.filter[0]},
                         {"R", problem.filter[1]},
                         {"S", problem.filter[2]},
                         {"splits", shape->splits},
                         {"slab", shape->partialElems},
                         {"w_sk", ws[0]},
                         {"w_sc", ws[1]},
                         {"w_sd", ws[2]},
                         {"w_sh", ws[3]},
                         {"w_sw", ws[4]}};
        plan.launches = {mainLaunch, accurate};
        return plan;
    }

    // dw K C T R S (an input channel's taps contiguous, channels `taps` apart) of several taps at
    // few splits: the tile reduce, which writes each output channel's run contiguously (the split
    // reduce writes such a dw a channel apart, taps elements between neighbours).
    const bool kctrs = (cg == 1 || ws[1] == taps)
                       && (problem.filter[0] == 1 || ws[2] == problem.filter[1] * problem.filter[2])
                       && (problem.filter[1] == 1 || ws[3] == problem.filter[2])
                       && (problem.filter[2] == 1 || ws[4] == 1);
    const auto tile = wrwReduceTileFor(problem.groups, kg, cg, taps, dispatchUnits);
    if(kctrs && taps >= 2 && shape->splits <= WRW_REDUCE_TILE_MAX_SPLITS && tile.blocks > 0)
    {
        ConvLaunch tiled;
        tiled.label = "reduce";
        tiled.auxiliary = "conv_wrw_reduce_tile";
        tiled.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))}};
        tiled.pointers = {{"partial", {}, "partials"}, {"grad_w", ConvOperand::W, {}}};
        tiled.ints = {{"G", problem.groups},
                      {"kg", kg},
                      {"cg", cg},
                      {"taps", taps},
                      {"splits", shape->splits},
                      {"slab", shape->partialElems},
                      {"tileK", tile.tileK},
                      {"tileC", tile.tileC},
                      {"tilesK", tile.tilesK},
                      {"tilesC", tile.tilesC},
                      {"w_k", ws[0]}};
        plan.launches = {mainLaunch, tiled};
        return plan;
    }
    // Every other split count: the quad reduce (conv_wrw_reduce_deep), the original's k3Reduce at 64
    // quads a block by 4 split groups; with many splits into few quads (its grid at most a third of
    // the units), smaller blocks (the original's k3ReduceDeep: wrwDeepReduceQuads) with 16 loads a
    // lane in flight. The shared conv_split_reduce sums in the same order but ran 1.6-2x the
    // original's k3Reduce (gfx942: generic row walk and 64-bit indexing; SALU 4-5x, VALU 2x).
    const int64_t quads = problem.groups * taps * kg * divUp(cg, 4);
    const bool deepGrid = shape->splits >= WRW_REDUCE_DEEP_MIN_SPLITS
                          && WRW_REDUCE_DEEP_UNIT_SHARE * divUp(quads, WRW_REDUCE_DEEP_MAX_QUADS)
                                 <= std::max<int64_t>(dispatchUnits, 1);
    ConvLaunch deep;
    deep.label = "reduce";
    deep.auxiliary = "conv_wrw_reduce_deep";
    deep.knobs = {
        {"dtype", std::string(jitkcDataTypeName(problem.dataType))},
        {"quads", deepGrid ? wrwDeepReduceQuads(quads, dispatchUnits) : WRW_REDUCE_DEEP_MAX_QUADS}};
    deep.pointers = {{"partial", {}, "partials"}, {"grad_w", ConvOperand::W, {}}};
    deep.ints = {{"G", problem.groups},
                 {"kg", kg},
                 {"cg", cg},
                 {"T", problem.filter[0]},
                 {"R", problem.filter[1]},
                 {"S", problem.filter[2]},
                 {"splits", shape->splits},
                 {"slab", shape->partialElems},
                 {"w_sk", ws[0]},
                 {"w_sc", ws[1]},
                 {"w_sd", ws[2]},
                 {"w_sh", ws[3]},
                 {"w_sw", ws[4]}};
    plan.launches = {mainLaunch, deep};
    return plan;
}

} // namespace

ConvPlan wrwPlan(const ConvProblem& problem, const KernelDefinition& kernel, int64_t dispatchUnits)
{
    ConvPlan plan = wrwPlanOnOperands(problem, kernel, dispatchUnits);
    if(plan.launches.empty() || !wrwIsTf32(kernel))
    {
        return plan;
    }
    // The TF32-class sibling: conv_tf32_split first writes three bf16 copies of x ([hi | hi' | lo])
    // and dy ([hi | lo | hi']), each the whole packed tensor, into "xs" and "ys"; the main launch
    // reads them as 3 N images (wrwLaunchProblem). The rest of the plan (partials, reduce, or dw
    // written at one split) is conv_wrw's, its dw f32.
    const auto xImage
        = pack_features::checkedProduct({problem.c, problem.in[0], problem.in[1], problem.in[2]});
    const auto yImage = pack_features::checkedProduct(
        {problem.k, problem.out[0], problem.out[1], problem.out[2]});
    const auto xBytes = xImage.has_value()
                            ? pack_features::checkedProduct({3, problem.n, *xImage, 2})
                            : std::nullopt;
    const auto yBytes = yImage.has_value()
                            ? pack_features::checkedProduct({3, problem.n, *yImage, 2})
                            : std::nullopt;
    if(!xBytes.has_value() || !yBytes.has_value())
    {
        return {};
    }
    ConvLaunch split;
    split.label = "split";
    split.auxiliary = "conv_tf32_split";
    split.pointers = {{"a_src", ConvOperand::X, {}},
                      {"a_dst", {}, "xs"},
                      {"b_src", ConvOperand::Y, {}},
                      {"b_dst", {}, "ys"}};
    split.ints = {{"a_outer", 1},
                  {"a_groups", 1},
                  {"a_cg", problem.n},
                  {"a_inner", *xImage},
                  {"a_pattern", WRW_TF32_X_PATTERN},
                  {"b_outer", 1},
                  {"b_groups", 1},
                  {"b_cg", problem.n},
                  {"b_inner", *yImage},
                  {"b_pattern", WRW_TF32_DY_PATTERN}};
    for(auto& binding : plan.launches.front().pointers)
    {
        if(binding.param == "x" || binding.param == "y")
        {
            binding
                = PointerBinding(binding.param, ConvOperand::X, binding.param == "x" ? "xs" : "ys");
        }
    }
    plan.launches.insert(plan.launches.begin(), split);
    plan.workspace.insert(plan.workspace.begin(), {{"xs", *xBytes}, {"ys", *yBytes}});
    return plan;
}

std::vector<EngineEntry> enginesOfWrw()
{
    return {engineEntry<Wrw>(), engineEntry<WrwTf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
