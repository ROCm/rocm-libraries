// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/hip_mlops_engine/HipMlopsKernelCompiler.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/descriptors/conv/direct/kernels/ConvDirectArgs.h"
#include "engines/kernel_ingestor_engine/packs/ConvDirectProblem.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvIgemmProblem.hpp"
#include "engines/kernel_ingestor_engine/packs/DeviceUnits.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file ConvDirectNative.cpp
 * @brief The native half of the stride-1 halo-tile direct convolution engines (CONV_DIRECT_FWD,
 *        CONV_DIRECT_BWD): graph matching, kernel matching, the tile planner, workspace sizing
 *        and dispatch.
 *
 * One HIPRTC source serves every architecture: a block stages its input halo in LDS once per
 * channel chunk and runs each filter tap as an MMA (MFMA on gfx908 to gfx950, WMMA on gfx11 and
 * gfx12; the implicit-GEMM core's atoms) or as FMA micro-tiles anywhere, in fp32, fp16 and bf16,
 * 2-D and 3-D, stride 1. Shapes are runtime; a catalog config fixes the filter extent, the atom
 * and the tile. A weight pre-pass formats the graph's filter (any layout, reflected for true
 * convolution, rotated and channel-swapped for backward data) into the fragment order a config
 * reads; activations that are not channels-last are staged through the workspace. Every config is
 * admitted on correctness and its ship list (the arch groups whose sweeps it won); autotune (UHD
 * later) ranks them.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using conv_naive::ConvDirection;

namespace conv_direct
{

namespace
{

constexpr long long INT_LIMIT = std::numeric_limits<int>::max();
constexpr long long BUFFER_LIMIT = std::numeric_limits<int>::max();
constexpr size_t WORKSPACE_ALIGNMENT = 256;
constexpr long long MAX_GRID_YZ = 65535;
constexpr long long MAX_SPLITS = 16;
/// Pixels and output channels of the rows reference tile (16 rows x 32 columns x 128 channels).
constexpr long long ROWS_LARGE_TILE_PIXELS = 16LL * 32;
constexpr long long ROWS_LARGE_TILE_CHANNELS = 128;
/// Persistent rounds past which a smaller rows tile declines.
constexpr long long ROWS_SMALL_TILE_ROUNDS = 8;
constexpr int SPATIAL = CONV_NAIVE_SPATIAL_DIMS;

long long divUp(long long value, long long divisor)
{
    return (value + divisor - 1) / divisor;
}

size_t alignUp(size_t value)
{
    return (value + WORKSPACE_ALIGNMENT - 1) / WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT;
}

bool fitsInt(long long value)
{
    return value >= -INT_LIMIT && value <= INT_LIMIT;
}

/// True when @p strides (n, c, d, h, w) are packed channels-last for @p extents; extent-1 axes
/// may carry any stride.
// NOLINTNEXTLINE(modernize-avoid-c-arrays) -- mirrors the kernel argument block's C arrays
bool channelsLast(const long long (&strides)[CONV_NAIVE_TENSOR_DIMS],
                  const std::array<long long, CONV_NAIVE_TENSOR_DIMS>& extents)
{
    long long expected = 1;
    for(const int axis : {1, 4, 3, 2, 0})
    {
        if(extents[static_cast<size_t>(axis)] != 1 && strides[axis] != expected)
        {
            return false;
        }
        expected *= extents[static_cast<size_t>(axis)];
    }
    return true;
}

/// True when @p strides (n, c, d, h, w) are packed channels-first for @p extents.
// NOLINTNEXTLINE(modernize-avoid-c-arrays) -- mirrors the kernel argument block's C arrays
bool channelsFirst(const long long (&strides)[CONV_NAIVE_TENSOR_DIMS],
                   const std::array<long long, CONV_NAIVE_TENSOR_DIMS>& extents)
{
    long long expected = 1;
    for(const int axis : {4, 3, 2, 1, 0})
    {
        if(extents[static_cast<size_t>(axis)] != 1 && strides[axis] != expected)
        {
            return false;
        }
        expected *= extents[static_cast<size_t>(axis)];
    }
    return true;
}

ConvIgemmCopyArgs copyOf5(const std::array<long long, 5>& dims,
                          const std::array<long long, 5>& srcStrides,
                          const std::array<long long, 5>& dstStrides,
                          int elementBytes)
{
    ConvIgemmCopyArgs copy{};
    copy.rank = 5;
    copy.total = 1;
    for(size_t i = 0; i < 5; ++i)
    {
        copy.dims[i] = dims[i];
        copy.srcStrides[i] = srcStrides[i];
        copy.dstStrides[i] = dstStrides[i];
        copy.total *= dims[i];
    }
    copy.elementBytes = elementBytes;
    return copy;
}

/// The activation @p strides (n, c, d, h, w) staged into (in) or out of (out) the workspace's
/// packed channels-last copy: by a tiled transpose when packed channels-first, else by the
/// strided copy.
Staging activationStaging(
    // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- mirrors the kernel argument block's C arrays
    const long long (&strides)[CONV_NAIVE_TENSOR_DIMS],
    long long n,
    long long c,
    // NOLINTNEXTLINE(modernize-avoid-c-arrays) -- mirrors the kernel argument block's C arrays
    const long long (&spatial)[SPATIAL],
    bool in,
    int elementBytes)
{
    Staging staging;
    staging.needed = true;
    const long long d = spatial[0];
    const long long h = spatial[1];
    const long long w = spatial[2];
    staging.bytes = static_cast<size_t>(n * d * h * w * c) * static_cast<size_t>(elementBytes);
    if(channelsFirst(strides, {n, c, d, h, w}))
    {
        // Per image a [C][DHW] <-> [DHW][C] transpose.
        staging.transpose = true;
        auto& t = staging.transposeArgs;
        t.batches = n;
        t.rows = in ? c : d * h * w;
        t.cols = in ? d * h * w : c;
        t.elementBytes = elementBytes;
        staging.copy.total = n * c * d * h * w;
        return staging;
    }
    const std::array<long long, 5> packed{d * h * w * c, h * w * c, w * c, c, 1};
    if(in)
    {
        // Destination order (n, d, h, w, c): coalesced on the packed side.
        staging.copy = copyOf5({n, d, h, w, c},
                               {strides[0], strides[2], strides[3], strides[4], strides[1]},
                               packed,
                               elementBytes);
    }
    else
    {
        // Destination order (n, c, d, h, w), the graph's order.
        staging.copy = copyOf5({n, c, d, h, w},
                               {d * h * w * c, 1, h * w * c, w * c, c},
                               {strides[0], strides[1], strides[2], strides[3], strides[4]},
                               elementBytes);
    }
    return staging;
}

/// The reduction step (k per MMA) of each conv_igemm atom the catalog uses: the weight format
/// granule.
int atomReductionStep(std::string_view atom)
{
    struct Entry
    {
        std::string_view name;
        int ka;
    };
    static constexpr std::array<Entry, 19> STEPS{{
        {"mfma16_f16", 16},     {"mfma32_f16", 8},      {"mfma16_bf16", 16},
        {"mfma32_bf16", 8},     {"mfma16_bf16_908", 8}, {"mfma32_bf16_908", 4},
        {"mfma16_f32", 4},      {"mfma32_f32", 2},      {"mfma16x32_f16", 32},
        {"mfma16x32_bf16", 32}, {"mfma32x16_f16", 16},  {"mfma32x16_bf16", 16},
        {"wmma11_f16", 16},     {"wmma11_bf16", 16},    {"wmma12_f16", 16},
        {"wmma12_bf16", 16},    {"wmma125_f16", 32},    {"wmma125_bf16", 32},
        {"wmma125_f32", 4},
    }};
    for(const auto& entry : STEPS)
    {
        if(entry.name == atom)
        {
            return entry.ka;
        }
    }
    return 0;
}

std::optional<int> intField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    const auto* number = std::get_if<int64_t>(&*value);
    if(number == nullptr || !fitsInt(*number))
    {
        return std::nullopt;
    }
    return static_cast<int>(*number);
}

std::optional<std::string> stringField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    const auto* text = std::get_if<std::string>(&*value);
    if(text == nullptr)
    {
        return std::nullopt;
    }
    return *text;
}

/// The tile: th x tw output pixels (tw a multiple of @p run) of ds planes.
struct Tile
{
    int th = 0, tw = 0, ds = 0, tilesW = 0, tilesH = 0, tilesD = 0;
    long long blocks = 0;
};

std::optional<Tile>
    tileFor(const K2Args& a, const Config& config, long long columnBlocks, long long computeUnits)
{
    const int pixels = config.blockPixels();
    const int run = config.fma ? config.tm : 1;
    // Channels-first tiles: K2_CF_MIN_TW columns wide where the output is (8 at least), within
    // the larger halo bound (k2CfHaloMax),
    const int haloMax = config.cf != 0 ? k2CfHaloMax(pixels, config.r, config.s)
                                       : k2HaloMax(pixels, config.r, config.s);
    // and in whole 8-column runs, so their channel-first stores are 16-byte runs.
    const int narrowest = config.cf != 0 ? std::min(K2_CF_MIN_TW, std::max(8, a.wo / 8 * 8)) : run;
    const int step = config.cf != 0 ? 8 : run;
    Tile best;
    double bestCost = -1.0;
    const int widest = std::min(pixels, static_cast<int>(divUp(a.wo, step) * step));
    for(int tw = narrowest; tw <= widest; tw += step)
    {
        int th = std::min(pixels / tw, a.ho);
        while(th > 0 && (th + config.r - 1) * (tw + config.s - 1) > haloMax)
        {
            --th;
        }
        if(th < 1)
        {
            continue;
        }
        const double tiles
            = static_cast<double>(divUp(a.ho, th)) * static_cast<double>(divUp(a.wo, tw));
        const double cost = tiles * (pixels + 0.5 * (th + config.r - 1) * (tw + config.s - 1));
        // On a tie, a width of whole 16-pixel runs: a 16-lane A fragment then reads 16
        // consecutive halo pixels of one row (one pass over the LDS banks) instead of two rows.
        const bool whole = tw % 16 == 0 && best.tw % 16 != 0;
        if(bestCost < 0 || cost < bestCost || (cost == bestCost && whole))
        {
            bestCost = cost;
            best.th = th;
            best.tw = tw;
        }
    }
    if(best.th < 1)
    {
        return std::nullopt;
    }
    best.tilesW = static_cast<int>(divUp(a.wo, best.tw));
    best.tilesH = static_cast<int>(divUp(a.ho, best.th));
    // Split depth until the grid has 4 blocks per CU when streaming (down to KD planes per block;
    // each block re-reads KD - 1 extra planes), 8 per CU otherwise (down to one plane).
    const int minDs = config.ring != 0 ? config.kd : 1;
    const long long spatial
        = static_cast<long long>(best.tilesW) * best.tilesH * a.n * columnBlocks;
    const long long target = (minDs == 1 ? 8 : 4) * std::max<long long>(1, computeUnits);
    best.ds = a.dout;
    while(best.ds > minDs && spatial * divUp(a.dout, best.ds) < target)
    {
        best.ds = std::max(minDs, (best.ds + 1) / 2);
    }
    best.tilesD = static_cast<int>(divUp(a.dout, best.ds));
    best.blocks = spatial * best.tilesD;
    return best;
}

/// Run tiles (RUN configs): the output is cut into strips of 16 columns (the last one the columns
/// left over); a block owns BM consecutive pixels of a strip's raster of rows over the planes, so
/// tiles span rows and planes and no pixel slot idles. Every run of a 16-wide strip starts a row,
/// so a 16-lane fragment reads 16 consecutive pixels of one staged row. A plane has Hv virtual
/// rows: at least the output's, and enough that a filter row's reach past a plane's last row lands
/// on the input's zero padding on both readings (max(out, in + max(leading pad, trailing pad))).
/// Declines strips whose stage would outgrow the config's.
std::optional<Tile> runTileFor(const K2Args& a, const Config& config, long long columnBlocks)
{
    constexpr int STRIP = 16;
    const long long trailH = static_cast<long long>(a.ho) + config.r - 1 - a.hi - a.ph;
    const long long hv = std::max<long long>(a.ho, a.hi + std::max<long long>(a.ph, trailH));
    const long long raster = static_cast<long long>(a.dout) * hv;
    const int ws = std::min(a.wo, STRIP);
    const int full = a.wo / ws;
    const int rest = a.wo - full * ws;
    if(k2RunHalo(config.bm, config.r, config.s, ws) > config.run
       || (rest > 0 && k2RunHalo(config.bm, config.r, config.s, rest) > config.run)
       || raster * ws + config.bm > INT_LIMIT)
    {
        return std::nullopt;
    }
    const long long perStrip = divUp(raster * ws, config.bm);
    const long long tiles = full * perStrip + (rest > 0 ? divUp(raster * rest, config.bm) : 0);
    if(tiles > INT_LIMIT || perStrip > INT_LIMIT)
    {
        return std::nullopt;
    }
    Tile t;
    t.th = static_cast<int>(hv);
    t.tw = ws;
    t.ds = static_cast<int>(perStrip);
    t.tilesW = static_cast<int>(tiles);
    t.tilesH = 1;
    t.tilesD = 1;
    t.blocks = tiles * a.n * columnBlocks;
    return t;
}

/// Whether a z-ring config's tiles leave part of an output plane (columns past the last whole
/// 16-column strip, or rows past the last whole tile row): the kernel then runs its edge tiles
/// (K2Z_EDGES).
bool zringEdges(const K2Args& a, const Config& config)
{
    return a.wo % 16 != 0 || a.ho % (config.bm / 16) != 0;
}

/// Z-ring tiles (zring configs): bm / 16 rows x 16 columns of every output plane; the grid's
/// units are (tile, output plane) pairs, at least ZRING_MIN_PLANES per compute unit, and the
/// launch is one block per unit (planFor). With edges, the whole 16-column strips (tilesW) take
/// tilesH tile rows each, and the columns left over take tilesD narrow tiles: wave row 0's
/// bm / 16 / wm fragments, each 16 / rem rows of the rem columns. Declines what the tile does not
/// serve: reduction channels that are not whole stages, output channels not a multiple of the
/// 4-channel store, an output plane past the 31-bit buffer window its stores address, or too few
/// units.
std::optional<Tile> zringTileFor(const DirectProblem& problem,
                                 const Config& config,
                                 long long columnBlocks,
                                 long long computeUnits)
{
    const auto& a = problem.args;
    const long long outPlaneBytes
        = static_cast<long long>(a.ho) * a.wo * a.k * (config.math ? 4 : problem.elementBytes);
    if(a.c % config.bc != 0 || a.k % 4 != 0 || outPlaneBytes >= BUFFER_LIMIT)
    {
        return std::nullopt;
    }
    Tile t;
    t.th = config.bm / 16;
    t.tw = 16;
    t.ds = a.dout;
    t.tilesW = static_cast<int>(divUp(a.wo, t.tw));
    t.tilesH = static_cast<int>(divUp(a.ho, t.th));
    t.tilesD = 1;
    long long tilesPer = static_cast<long long>(t.tilesW) * t.tilesH;
    if(zringEdges(a, config))
    {
        const int rem = a.wo % 16;
        t.tilesW = a.wo / 16;
        if(rem > 0)
        {
            // A narrow tile's rows: bm / 16 / wm fragments of 16 / rem rows each.
            const long long narrowRows
                = static_cast<long long>(config.bm / 16 / config.wm) * (16 / rem);
            t.tilesD = static_cast<int>(divUp(a.ho, narrowRows));
        }
        else
        {
            t.tilesD = 0;
        }
        tilesPer = static_cast<long long>(t.tilesW) * t.tilesH + t.tilesD;
    }
    const long long units = tilesPer * a.n * columnBlocks * a.dout;
    if(units > INT_LIMIT || units < ZRING_MIN_PLANES * computeUnits)
    {
        return std::nullopt;
    }
    t.blocks = units;
    return t;
}

/// The bytes of the largest window a config's input loads address from one 64-bit base
/// (k2Window): the halo rows of one plane (halo and rows tiles; rows from the halo's first row in
/// the input), the planes a run tile's rows span, one plane (z-ring), a chunk's channel rows of
/// the whole image (channels-first), and the whole image where the tile does not rebase: line
/// tiles (a one-row image is one halo row) and batch unfold (un images share one buffer). The
/// loads' offsets within a window are 32-bit, so the planner declines a window of 2 GiB or more.
long long inputWindowBytes(
    const K2Args& a, const Config& config, const Tile& tile, long long reduction, int operandBytes)
{
    const long long row = static_cast<long long>(a.wi) * reduction * operandBytes;
    const long long plane = row * a.hi;
    if(config.cf != 0)
    {
        return static_cast<long long>(config.bc) * a.di * a.hi * a.wi * operandBytes;
    }
    if(config.zring)
    {
        return plane;
    }
    if(config.rows)
    {
        if(config.line != 0 || config.un > 1)
        {
            return plane * a.di * config.un;
        }
        return (tile.th + static_cast<long long>(config.r - 1) * config.dil) * row;
    }
    if(config.run != 0)
    {
        // A tile covers at most (ws - 1 + bm + ws - 1) / ws rows of its strip (ws the narrowest
        // strip's width), th virtual rows a plane.
        const long long ws = a.wo % tile.tw != 0 ? a.wo % tile.tw : tile.tw;
        const long long rows = (2 * ws - 2 + config.bm) / ws;
        return (divUp(rows, tile.th) + 1) * plane;
    }
    return (tile.th + static_cast<long long>(config.r) - 1) * row;
}

} // namespace

std::optional<DirectProblem> parseDirectProblem(const MatchContext& context,
                                                ConvDirection direction,
                                                conv_naive::Fusion fusion)
{
    if(direction != ConvDirection::FORWARD && direction != ConvDirection::BACKWARD_DATA)
    {
        return std::nullopt;
    }
    auto base = conv_naive::parseConvNaiveProblem(context, direction, fusion);
    if(!base.has_value())
    {
        return std::nullopt;
    }
    const auto& a = base->args;
    int elementBytes = 0;
    switch(base->dataType)
    {
    case data_objects::DataType::FLOAT:
        elementBytes = 4;
        break;
    case data_objects::DataType::HALF:
    case data_objects::DataType::BFLOAT16:
        elementBytes = 2;
        break;
    default:
        return std::nullopt;
    }
    // 2-D and 3-D; a 1-D convolution is a one-row 2-D one, which only line configs serve.
    if(base->spatialRank < 1 || base->spatialRank > 3)
    {
        return std::nullopt;
    }
    if(a.groups != 1)
    {
        return std::nullopt;
    }
    for(const long long value : {a.n, a.c, a.k})
    {
        if(value < 1 || value > INT_LIMIT)
        {
            return std::nullopt;
        }
    }
    // Dilation: one value on every axis the filter spans (an axis of filter extent 1 has no
    // taps to space), 1 in 3-D.
    long long dilation = 1;
    for(int axis = 0; axis < SPATIAL; ++axis)
    {
        if(a.dilation[axis] < 1 || a.dilation[axis] > INT_LIMIT)
        {
            return std::nullopt;
        }
        if(a.filter[axis] > 1 && a.dilation[axis] != 1)
        {
            if(dilation != 1 && dilation != a.dilation[axis])
            {
                return std::nullopt;
            }
            dilation = a.dilation[axis];
        }
    }
    for(int axis = 0; axis < SPATIAL; ++axis)
    {
        if(a.filter[axis] > 1 && a.dilation[axis] != dilation)
        {
            return std::nullopt;
        }
    }
    if(dilation != 1 && base->spatialRank == 3)
    {
        return std::nullopt;
    }
    for(int axis = 0; axis < SPATIAL; ++axis)
    {
        if(a.stride[axis] != 1)
        {
            return std::nullopt;
        }
        for(const long long value :
            {a.inSpatial[axis], a.outSpatial[axis], a.filter[axis], a.prePadding[axis]})
        {
            if(!fitsInt(value))
            {
                return std::nullopt;
            }
        }
    }
    // One-row images (1-D, or 2-D of one row) with a 1 x S filter: the line configs' shape.
    const bool oneRow = a.inSpatial[0] == 1 && a.inSpatial[1] == 1 && a.outSpatial[1] == 1
                        && a.filter[0] == 1 && a.filter[1] == 1;
    const bool knownFilter
        = std::any_of(FILTERS.begin(),
                      FILTERS.end(),
                      [&](const std::array<int, 3>& f) {
                          return f[0] == a.filter[0] && f[1] == a.filter[1] && f[2] == a.filter[2];
                      })
          || (oneRow && std::any_of(LINE_FILTERS.begin(), LINE_FILTERS.end(), [&](int s) {
                  return s == a.filter[2];
              }));
    if(!knownFilter || (base->spatialRank == 1 && !oneRow))
    {
        return std::nullopt;
    }

    DirectProblem problem;
    problem.direction = direction;
    problem.elementBytes = elementBytes;
    problem.xUid = base->operands.x;
    problem.wUid = base->operands.w;
    problem.yUid = base->operands.y;
    for(size_t i = 0; i < 5; ++i)
    {
        problem.wStrides[i] = a.wStrides[i];
    }
    problem.flip = a.flipFilter != 0 ? 1 : 0;
    problem.dilation = static_cast<int>(dilation);
    problem.oneRow = oneRow;
    problem.spatialRank = static_cast<int>(base->spatialRank);

    const bool forward = direction == ConvDirection::FORWARD;
    // The forward form: backward data convolves dy (k channels, output extents) into dx.
    const long long inC = forward ? a.c : a.k;
    const long long outC = forward ? a.k : a.c;
    const auto& inExt = forward ? a.inSpatial : a.outSpatial;
    const auto& outExt = forward ? a.outSpatial : a.inSpatial;
    auto& k2 = problem.args;
    k2.n = static_cast<int>(a.n);
    k2.c = static_cast<int>(inC);
    k2.k = static_cast<int>(outC);
    k2.di = static_cast<int>(inExt[0]);
    k2.hi = static_cast<int>(inExt[1]);
    k2.wi = static_cast<int>(inExt[2]);
    k2.dout = static_cast<int>(outExt[0]);
    k2.ho = static_cast<int>(outExt[1]);
    k2.wo = static_cast<int>(outExt[2]);
    // Backward data pads dy by the dilated filter's reach less the forward padding.
    const std::array<long long, 3> pads
        = {forward ? a.prePadding[0] : (a.filter[0] - 1) * a.dilation[0] - a.prePadding[0],
           forward ? a.prePadding[1] : (a.filter[1] - 1) * a.dilation[1] - a.prePadding[1],
           forward ? a.prePadding[2] : (a.filter[2] - 1) * a.dilation[2] - a.prePadding[2]};
    k2.pd = static_cast<int>(pads[0]);
    k2.ph = static_cast<int>(pads[1]);
    k2.pw = static_cast<int>(pads[2]);
    k2.splits = 1;

    // Images of any size: the kernels address their input through 64-bit window bases, and the
    // planner bounds each config's windows (inputWindowBytes).
    if(static_cast<long long>(a.n) * k2.dout * k2.ho * k2.wo < 1)
    {
        return std::nullopt;
    }

    // Activations: forward reads x and writes y, backward data reads dy and writes dx.
    const auto& inStrides = forward ? a.xStrides : a.yStrides;
    const auto& outStrides = forward ? a.yStrides : a.xStrides;
    if(!channelsLast(inStrides, {a.n, inC, inExt[0], inExt[1], inExt[2]}))
    {
        problem.in = activationStaging(inStrides, a.n, inC, inExt, true, elementBytes);
    }
    if(!channelsLast(outStrides, {a.n, outC, outExt[0], outExt[1], outExt[2]}))
    {
        problem.out = activationStaging(outStrides, a.n, outC, outExt, false, elementBytes);
    }
    size_t offset = 0;
    for(auto* staging : {&problem.in, &problem.out})
    {
        if(staging->needed)
        {
            staging->workspaceOffset = offset;
            offset = alignUp(offset + staging->bytes);
        }
    }
    problem.stagingBytes = offset;
    problem.base = *base;
    return problem;
}

std::optional<Config> configOf(const KernelDefinition& kernel)
{
    Config config;
    const auto kind = stringField(kernel, "kind");
    const auto atom = stringField(kernel, "atom");
    const auto archs = stringField(kernel, "archs");
    if(!kind.has_value() || !atom.has_value() || !archs.has_value()
       || (*kind != "mma" && *kind != "fma" && *kind != "rows" && *kind != "zring"))
    {
        return std::nullopt;
    }
    config.fma = *kind == "fma";
    config.rows = *kind == "rows";
    config.zring = *kind == "zring";
    config.atom = *atom;
    config.archs = *archs;
    const auto info = conv_igemm::atomNamed(config.atom);
    if(!info.has_value() || (info->wave == 0) != config.fma)
    {
        return std::nullopt;
    }
    config.kernelType = info->kernelType;
    config.wave = info->wave;
    int math = 0;
    int atomId = 0;
    int rowsKnob = 0;
    const std::array<std::pair<const char*, int*>, 32> ints{
        {{"atom_id", &atomId},   {"math", &math},          {"kd", &config.kd},
         {"r", &config.r},       {"s", &config.s},         {"bm", &config.bm},
         {"bn", &config.bn},     {"bc", &config.bc},       {"wm", &config.wm},
         {"wn", &config.wn},     {"vec", &config.vec},     {"ring", &config.ring},
         {"bl", &config.bl},     {"split", &config.split}, {"tm", &config.tm},
         {"tn", &config.tn},     {"nt", &config.nt},       {"threads", &config.threads},
         {"pipe", &config.pipe}, {"rows", &rowsKnob},      {"pw", &config.pw},
         {"fn", &config.fn},     {"wp", &config.wp},       {"wq", &config.wq},
         {"wk", &config.wk},     {"pp", &config.pp},       {"epi", &config.epi},
         {"un", &config.un},     {"cf", &config.cf},       {"dil", &config.dil},
         {"line", &config.line}, {"bpu", &config.bpu}}};
    for(const auto& [name, target] : ints)
    {
        const auto value = intField(kernel, name);
        if(!value.has_value())
        {
            return std::nullopt;
        }
        *target = *value;
    }
    if((math != 0 && math != 1) || rowsKnob != (config.rows ? 1 : 0))
    {
        return std::nullopt;
    }
    // Dilation is a 2-D rows knob (one image per MFMA column group); so are line tiles, of 1 x S
    // filters, without ping-pong or split.
    if(config.dil < 1 || (config.dil != 1 && (!config.rows || config.kd != 1 || config.un != 1))
       || (config.line != 0
           && (config.line != 1 || !config.rows || config.kd != 1 || config.r != 1 || config.un != 1
               || config.pp != 0 || config.split != 0)))
    {
        return std::nullopt;
    }
    // Resident blocks per unit: rows configs only.
    if(config.bpu < 1 || config.bpu > 3 || (config.bpu != 1 && !config.rows))
    {
        return std::nullopt;
    }
    // The rows knobs belong to rows configs only; the halo-tile knobs to the others.
    const bool rowsFields = config.pw != 0 || config.fn != 0 || config.wp != 0 || config.wq != 0
                            || config.wk != 0 || config.pp != 0 || config.epi != 0
                            || config.un != 0;
    if(config.rows)
    {
        if(config.pw < 1 || config.fn < 1 || config.wp < 1 || config.wq < 1 || config.wk < 1
           || (config.pp != 0 && config.pp != 1) || (config.pp == 1 && config.wk != 2)
           || (config.epi != 0 && config.epi != 1) || config.ring != 0 || config.bl != 0
           || (config.split != 0 && (config.kd != 1 || config.pp != 0)) || config.wm != 0
           || config.wn != 0 || config.bm != config.wp * config.pw
           || config.bn != config.wk * config.fn * 16
           || (config.un != 1 && config.un != 2 && config.un != 4)
           || (config.un > 1 && config.kd != 1) || config.cf < 0 || config.cf > 2
           || (config.cf != 0
               && (config.un != 1 || config.split != 0 || config.pp != 0 || config.epi != 0
                   || math != 0 || conv_igemm::atomElement(config.atom) == "f32")))
        {
            return std::nullopt;
        }
    }
    else if(rowsFields
            || (config.cf != 0
                && (config.cf != 1 || config.atom == "fma" || config.bl != 0 || config.split != 0
                    || math != 0 || conv_igemm::atomElement(config.atom) == "f32")))
    {
        // Channels-first halo tiles: 16-bit matrix-core, register-path weights, no split.
        return std::nullopt;
    }
    // The cross-chunk prefetch (absent: 0): halo tiles with register-path weights,
    // channels-last.
    config.xpf = intField(kernel, "xpf").value_or(0);
    if(config.xpf != 0
       && (config.xpf != 1 || config.rows || config.atom == "fma" || config.bl != 0
           || config.cf != 0))
    {
        return std::nullopt;
    }
    // Run tiles (absent: 0): halo tiles, matrix-core, register-path weights, channels-last,
    // non-ring; the value is the stage's pixels.
    config.run = intField(kernel, "run").value_or(0);
    if(config.run != 0
       && (config.run < 1 || config.rows || config.fma || config.ring != 0 || config.bl != 0
           || config.cf != 0))
    {
        return std::nullopt;
    }
    config.math = math == 1;
    const bool known
        = std::any_of(FILTERS.begin(),
                      FILTERS.end(),
                      [&](const std::array<int, 3>& f) {
                          return f[0] == config.kd && f[1] == config.r && f[2] == config.s;
                      })
          || (config.line != 0 && std::any_of(LINE_FILTERS.begin(), LINE_FILTERS.end(), [&](int s) {
                  return s == config.s;
              }));
    // Ring 2 is the z-ring tile's, and only its.
    if(!known || config.bc < 1 || config.vec < 1 || config.bc % config.vec != 0
       || (config.zring ? config.ring != 2 : config.ring != 0 && config.ring != 1)
       || (config.bl != 0 && config.bl != 1) || (config.split != 0 && config.split != 1)
       || (config.pipe != 0 && config.pipe != 1))
    {
        return std::nullopt;
    }
    if(config.fma)
    {
        if(config.tm < 1 || config.tn < 1 || config.nt < 1 || config.threads < 1
           || config.threads % config.nt != 0 || config.math || config.bl != 0 || config.split != 0)
        {
            return std::nullopt;
        }
        config.ka = 1;
    }
    else
    {
        const int step = atomReductionStep(config.atom);
        // A rows config's waves are wp x wq x wk (checked above), not wm x wn.
        if(step == 0 || config.bm < 1 || config.bn < 1
           || (!config.rows && (config.wm < 1 || config.wn < 1)) || config.bc % step != 0)
        {
            return std::nullopt;
        }
        config.ka = config.bl != 0 ? config.bc : step;
    }
    if(config.zring)
    {
        // 16 x 16 MFMA atoms on 16-bit operands, a 16-byte channel vector; tiles of whole 16-row
        // M blocks per wave row and 16-channel N blocks per wave column; stages of whole 64-byte
        // channel blocks, which the weights are formatted in (ka) so each fragment load reads
        // whole 128-byte lines.
        const auto element = conv_igemm::atomElement(config.atom);
        constexpr int ZRING_BLOCK_BYTES = 64;
        const bool mfma16
            = config.atom.rfind("mfma16_", 0) == 0 || config.atom.rfind("mfma16x32_", 0) == 0;
        if(!mfma16 || config.wave != 64 || (element != "f16" && element != "bf16") || config.math
           || config.kd < 2 || config.vec * 2 != 16 || config.bl != 0 || config.split != 0
           || config.cf != 0 || config.xpf != 0 || config.run != 0 || config.bm % 16 != 0
           || (config.bm / 16) % config.wm != 0 || config.bn % (16 * config.wn) != 0
           || config.bc % (ZRING_BLOCK_BYTES / 2) != 0)
        {
            return std::nullopt;
        }
        config.ka = ZRING_BLOCK_BYTES / 2;
    }
    return config;
}

bool shipsTo(std::string_view archs, std::string_view gcnArchName)
{
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    if(arch.empty())
    {
        return false;
    }
    size_t start = 0;
    while(start <= archs.size())
    {
        const size_t end = std::min(archs.find(',', start), archs.size());
        const auto group = archs.substr(start, end - start);
        if(group == "any" || group == arch
           || ((group == "gfx11" || group == "gfx12") && arch.rfind(group, 0) == 0))
        {
            return true;
        }
        start = end + 1;
    }
    return false;
}

int64_t ldsLimitOf(std::string_view gcnArchName)
{
    // CDNA4 is gfx950 alone; the stripped name keys the family.
    return hipdnn_plugin_sdk::stripArchFeatures(gcnArchName).rfind("gfx95", 0) == 0 ? 160 * 1024
                                                                                    : 64 * 1024;
}

int64_t rowsLdsBytes(const Config& config)
{
    if(!config.rows)
    {
        return 0;
    }
    // The operand is the atom's element (three-bf16 runs on bf16 atoms).
    const int64_t operandBytes = conv_igemm::atomElement(config.atom) == "f32" ? 4 : 2;
    // A line config stages one halo line of its wp pw segments of 16 wq columns.
    const int64_t haloRows = config.line != 0
                                 ? 1
                                 : static_cast<int64_t>(config.wp) * config.pw
                                       + static_cast<int64_t>(config.r - 1) * config.dil;
    const int64_t tileColumns
        = static_cast<int64_t>(config.wq) * 16
          * (config.line != 0 ? static_cast<int64_t>(config.wp) * config.pw : 1);
    const int64_t haloReach = static_cast<int64_t>(config.s - 1) * config.dil;
    if(config.cf != 0)
    {
        // Raw stage: per halo row bc channel rows of the 8-column runs covering the halo from
        // its 8-aligned start (an even count: whole 16-column transpose blocks); plus one
        // channels-last stage.
        const int64_t runs = ((7 + tileColumns + haloReach + 7) / 8 + 1) / 2 * 2;
        return haloRows * config.bc * runs * 16
               + haloRows * (tileColumns + haloReach) * config.bc * operandBytes;
    }
    // un images' halo rows side by side, (16 wq / un + (s - 1) dil) pixels each.
    const int64_t haloColumns
        = static_cast<int64_t>(config.un) * (tileColumns / config.un + haloReach);
    return 2 * haloRows * haloColumns * config.bc * operandBytes;
}

int64_t zringLdsBytes(const Config& config, std::string_view gcnArchName)
{
    if(!config.zring)
    {
        return 0;
    }
    const int64_t period
        = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName).rfind("gfx95", 0) == 0 ? 16 : 8;
    // The stage holds a whole tile's or (edge tiles) a narrow tile's, whichever is more:
    // k2zNarrowSlots in the kernel.
    int64_t positions = static_cast<int64_t>(config.bm / 16 + config.r - 1) * (16 + config.s - 1);
    for(int w = 1; w < 16; ++w)
    {
        positions = std::max<int64_t>(
            positions,
            static_cast<int64_t>(config.bm / 16 / config.wm * (16 / w) + config.r - 1)
                * (w + config.s - 1));
    }
    const int64_t padded = (positions + period - 1) / period * period;
    // 16-byte chunks of the 16-bit operand: bc / 8 per position.
    return 2 * (padded * (config.bc / 8) * 16 + 16);
}

bool configRunsOn(const Config& config, std::string_view gcnArchName)
{
    // Channels-first rows run wherever rows run: 16-byte DMA and transpose reads on gfx950,
    // dword DMA and a gather transpose on the other MFMA parts.
    return conv_igemm::atomRunsOn(config.atom, gcnArchName) && shipsTo(config.archs, gcnArchName)
           && rowsLdsBytes(config) * config.bpu <= ldsLimitOf(gcnArchName)
           && zringLdsBytes(config, gcnArchName) <= ldsLimitOf(gcnArchName);
}

std::optional<Plan>
    planFor(const DirectProblem& problem, const Config& config, int64_t computeUnits, int xcds)
{
    const auto& a = problem.args;
    if(computeUnits < 1)
    {
        return std::nullopt;
    }
    Plan plan;
    plan.args = a;
    const long long reduction = static_cast<long long>(a.c) * (config.math ? 3 : 1);
    const long long columns = config.blockColumns();
    const long long columnBlocks = divUp(a.k, columns);
    const long long chunks = divUp(reduction, config.bc);
    const long long cpad = chunks * config.bc;
    const long long kpad = columnBlocks * columns;
    const long long taps = static_cast<long long>(config.kd) * config.r * config.s;
    plan.cpad = static_cast<int>(std::min(cpad, INT_LIMIT));
    plan.weightElems = taps * cpad * kpad;
    // The kernels read the formatted weights through one buffer of 31-bit byte offsets.
    const long long weightOperandBytes = config.math ? 2 : problem.elementBytes;
    if(reduction % config.vec != 0 || columnBlocks > MAX_GRID_YZ || cpad > INT_LIMIT
       || plan.weightElems >= INT_LIMIT || plan.weightElems * weightOperandBytes >= BUFFER_LIMIT)
    {
        return std::nullopt;
    }
    std::optional<Tile> tile;
    if(config.rows)
    {
        // Fixed tile of one output plane; each block walks tiles, one block per compute unit at
        // most. A 2-D config (kd 1) takes 2-D problems; a 3-D one walks every output plane.
        Tile t;
        // Batch unfold (un > 1): a tile is 16 wq / un columns of un consecutive images. A line
        // tile is wp pw segments of 16 wq columns of the one row, end to end.
        t.th = config.line != 0 ? 1 : config.wp * config.pw;
        t.tw = config.line != 0 ? config.wp * config.pw * config.wq * 16
                                : config.wq * 16 / config.un;
        t.ds = 1;
        t.tilesW = static_cast<int>(divUp(a.wo, t.tw));
        t.tilesH = static_cast<int>(divUp(a.ho, t.th));
        t.tilesD = 1;
        t.blocks = static_cast<long long>(t.tilesW) * t.tilesH * divUp(a.n, config.un) * a.dout
                   * columnBlocks;
        // The halo moves in 16-byte granules of whole channels; the tile count fits an int (the
        // input windows are bounded below, inputWindowBytes).
        const int operandBytes = config.math ? 2 : problem.elementBytes;
        if(config.vec * operandBytes != 16 || (config.kd == 1 && (a.dout != 1 || a.di != 1))
           || t.blocks > INT_LIMIT)
        {
            return std::nullopt;
        }
        // Channels-first: both activations packed channels-first (the graph layout the staged
        // configs transpose), and input rows of whole dwords (16-byte runs where the DMA is
        // 16 bytes: admitted() checks the device).
        if(config.cf != 0
           && (!problem.in.needed || !problem.in.transpose || !problem.out.needed
               || !problem.out.transpose || (a.wi * operandBytes) % 4 != 0))
        {
            return std::nullopt;
        }
        // gfx950 16-bit rows tiles smaller than the 16 x 32 x 128 tile serve tail-bound grids:
        // past ROWS_SMALL_TILE_ROUNDS persistent rounds the tail is a small share and the large
        // tile is ahead (MI355X, 384^2-1024^2 VAE layers), so they decline instead of near-tying
        // it under autotune. Tiles compare by the output channels they compute: with fewer than
        // 128 (whole 16-channel blocks), the reference tile's columns past them are idle, and a
        // tile as narrow as the channels does the same work in fewer MMAs.
        const long long kBlocked = divUp(a.k, 16) * 16;
        const long long refChannels = std::min(ROWS_LARGE_TILE_CHANNELS, kBlocked);
        const long long tileChannels = kBlocked < ROWS_LARGE_TILE_CHANNELS
                                           ? std::min<long long>(config.blockColumns(), kBlocked)
                                           : config.blockColumns();
        const long long tilePixels = config.line != 0
                                         ? static_cast<long long>(t.tw)
                                         : static_cast<long long>(t.th) * config.wq * 16;
        // bpu resident blocks of a tile work as one bpu times larger.
        const long long tilePixelChannels = tilePixels * tileChannels * config.bpu;
        if(config.split == 0 && !config.math && config.cf == 0
           && config.atom.rfind("mfma16x32_", 0) == 0
           && tilePixelChannels < ROWS_LARGE_TILE_PIXELS * refChannels
           && t.blocks > ROWS_SMALL_TILE_ROUNDS * std::max<int64_t>(1, computeUnits))
        {
            return std::nullopt;
        }
        tile = t;
    }
    else
    {
        // Channels-first halo tiles: both activations packed channels-first, input rows of whole
        // 2-element runs, and outputs at least 8 columns wide.
        if(config.cf != 0
           && (!problem.in.needed || !problem.in.transpose || !problem.out.needed
               || !problem.out.transpose || a.wi % 2 != 0 || a.wo < 8))
        {
            return std::nullopt;
        }
        if(config.zring)
        {
            tile = zringTileFor(problem, config, columnBlocks, computeUnits);
        }
        else
        {
            tile = config.run != 0 ? runTileFor(a, config, columnBlocks)
                                   : tileFor(a, config, columnBlocks, computeUnits);
        }
    }
    if(!tile.has_value())
    {
        return std::nullopt;
    }
    // The default build addresses each image through one buffer of 31-bit offsets: the input
    // image as the graph holds it and as the kernel reads it (3C bf16 channels for three-bf16;
    // un images under batch unfold), and a z-ring's output image. Past that the config runs the
    // K2_LARGE build, whose loads address bounded windows from 64-bit bases (inputWindowBytes);
    // its rows kernels count rows of the image in 32 bits.
    {
        const int operandBytes = config.math ? 2 : problem.elementBytes;
        const long long pixels = static_cast<long long>(a.di) * a.hi * a.wi;
        const long long outImageBytes = static_cast<long long>(a.dout) * a.ho * a.wo * a.k
                                        * (config.math ? 4 : problem.elementBytes);
        const bool fits
            = pixels * a.c * problem.elementBytes < BUFFER_LIMIT
              && pixels * reduction * operandBytes * std::max(1, config.un) < BUFFER_LIMIT
              && (!config.zring || outImageBytes < BUFFER_LIMIT);
        if(!fits
           && (inputWindowBytes(a, config, *tile, reduction, operandBytes) >= BUFFER_LIMIT
               || (config.rows && static_cast<long long>(a.di) * a.hi > INT_LIMIT)))
        {
            return std::nullopt;
        }
        plan.large = !fits;
    }
    const long long gridX
        = static_cast<long long>(tile->tilesW) * tile->tilesH * tile->tilesD * a.n;
    // A staging transpose is one launch of a 256-thread block per tile.
    for(const Staging* staging : {&problem.in, &problem.out})
    {
        if(config.cf == 0 && staging->needed && staging->transpose)
        {
            const auto& t = staging->transposeArgs;
            constexpr long long TILE = CONV_IGEMM_TRANSPOSE_TILE;
            if((t.cols + TILE - 1) / TILE * ((t.rows + TILE - 1) / TILE) * t.batches * 256
               > static_cast<long long>(std::numeric_limits<uint32_t>::max()))
            {
                return std::nullopt;
            }
        }
    }
    // One dispatch addresses at most 2^32 - 1 work items along x. Rows and z-ring configs launch
    // at most one block per unit (a z-ring's units are bounded by zringTileFor; its tilesD counts
    // narrow tiles, so gridX is not its grid).
    if(!config.zring
       && (gridX > INT_LIMIT
           || (!config.rows
               && gridX * config.blockThreads()
                      > static_cast<long long>(std::numeric_limits<uint32_t>::max()))))
    {
        return std::nullopt;
    }
    auto& k2 = plan.args;
    k2.th = tile->th;
    k2.tw = tile->tw;
    k2.ds = tile->ds;
    k2.tilesW = tile->tilesW;
    k2.tilesH = tile->tilesH;
    k2.tilesD = tile->tilesD;
    k2.kpad = static_cast<int>(kpad);
    k2.ca = static_cast<int>(cpad / config.ka);
    k2.c = static_cast<int>(reduction);
    k2.splits = 1;
    k2.cps = static_cast<int>(chunks);
    plan.outElems = static_cast<long long>(a.n) * a.dout * a.ho * a.wo * a.k;
    if(config.split != 0 && config.rows)
    {
        // Rows (one persistent block per unit): split-C serves only a grid whose tiles leave at
        // least three quarters of the units idle (MI355X: 1.4x on n1 c640 64^2 at 40 tiles, 0.7-0.9x
        // at 128-250 tiles, where the fp32 partials cost more than the fill gains), so larger
        // layers keep the single-pass configs; 2+ chunks per split, <= 16 splits.
        if(tile->blocks * 4 > computeUnits)
        {
            return std::nullopt;
        }
        const long long splits
            = std::min({MAX_SPLITS, chunks / 2, divUp(computeUnits, tile->blocks)});
        if(splits < 2)
        {
            return std::nullopt;
        }
        k2.cps = static_cast<int>(divUp(chunks, splits));
        k2.splits = static_cast<int>(divUp(chunks, k2.cps));
    }
    else if(config.split != 0)
    {
        // Split only an under-filled grid: below 2 blocks per CU, 2+ chunks per split, <= 16.
        // A grid that needs no split declines: the config's split-0 twin runs the same tile and
        // chunk order in one launch, where this one would add the partials and the reduce.
        const long long wanted = 2 * std::max<int64_t>(1, computeUnits);
        const long long splits
            = tile->blocks < wanted && chunks >= 4
                  ? std::min({MAX_SPLITS, chunks / 2, divUp(wanted, tile->blocks)})
                  : 1;
        if(splits < 2)
        {
            return std::nullopt;
        }
        k2.cps = static_cast<int>(divUp(chunks, splits));
        k2.splits = static_cast<int>(divUp(chunks, k2.cps));
    }
    plan.grid[0] = static_cast<unsigned int>(gridX);
    plan.grid[1] = static_cast<unsigned int>(columnBlocks);
    plan.grid[2] = static_cast<unsigned int>(k2.splits);
    // XCD-local tile runs (halo tiles, one split): the XCD count of the device, and runs of two
    // blocks per compute unit of an XCD, the blocks it starts together.
    // Rows configs walk their tiles in per-XCD shares of the same count.
    k2.xcds = (config.rows || k2.splits == 1) && xcds > 1 ? xcds : 0;
    k2.xcdRun = k2.xcds > 1 && !config.rows
                    ? static_cast<int>(std::max<int64_t>(1, 2 * computeUnits / k2.xcds))
                    : 0;
    if(config.zring)
    {
        // One block per unit; the kernel splits the units into balanced ranges by its grid size.
        k2.xcds = 0;
        k2.xcdRun = 0;
        plan.grid[0] = static_cast<unsigned int>(std::min<long long>(tile->blocks, computeUnits));
        plan.grid[1] = 1;
        plan.grid[2] = 1;
    }
    if(config.rows)
    {
        // One 1-D grid of at most bpu blocks per unit; the kernel walks the tiles.
        plan.grid[0] = static_cast<unsigned int>(
            std::min<long long>(tile->blocks * k2.splits, computeUnits * config.bpu));
        plan.grid[1] = 1;
        plan.grid[2] = 1;
    }

    // Workspace: [staged activations][formatted weights][three-bf16 input][split partials];
    // channels-first configs stage nothing.
    size_t offset = config.cf != 0 ? 0 : problem.stagingBytes;
    plan.weightOffset = offset;
    plan.weightBytes = static_cast<size_t>(plan.weightElems)
                       * static_cast<size_t>(config.math ? 2 : problem.elementBytes);
    offset = alignUp(offset + plan.weightBytes);
    if(config.math)
    {
        const long long pixels = static_cast<long long>(a.n) * a.di * a.hi * a.wi;
        plan.splitInputOffset = offset;
        plan.splitInputBytes = static_cast<size_t>(pixels * reduction * 2);
        offset = alignUp(offset + plan.splitInputBytes);
    }
    if(config.split != 0)
    {
        plan.partialOffset = offset;
        plan.partialBytes = static_cast<size_t>(k2.splits * plan.outElems) * sizeof(float);
        offset = alignUp(offset + plan.partialBytes);
    }
    plan.workspaceBytes = offset;
    return plan;
}

} // namespace conv_direct

namespace
{

using conv_direct::Config;
using conv_direct::DirectProblem;
using conv_direct::Plan;
using conv_direct::Staging;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view FWD_GRAPH_MATCHER_SYMBOL = "hipkernel.conv_direct_fwd.graph_match";
constexpr std::string_view BWD_GRAPH_MATCHER_SYMBOL = "hipkernel.conv_direct_bwd.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.conv_direct.kernel_match";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.conv_direct.dispatch";
/// The other kernels of the same source, under their own entry points.
constexpr std::string_view FORMAT_ENTRY_POINT = "ConvDirectFormat";
constexpr std::string_view SPLIT_INPUT_ENTRY_POINT = "ConvDirectSplitInput";
constexpr std::string_view REDUCE_ENTRY_POINT = "ConvDirectReduce";
constexpr std::string_view COPY_ENTRY_POINT = "ConvDirectCopy";
constexpr std::string_view TRANSPOSE_ENTRY_POINT = "ConvDirectTranspose";
constexpr unsigned int AUX_BLOCK = 256;
constexpr long long AUX_MAX_BLOCKS = 1LL << 20;

constexpr std::string_view X_TOKEN = "conv_direct.x.uid";
constexpr std::string_view W_TOKEN = "conv_direct.w.uid";
constexpr std::string_view Y_TOKEN = "conv_direct.y.uid";
constexpr std::string_view DTYPE_TOKEN = "conv_direct.dtype";
constexpr std::string_view DIRECTION_TOKEN = "conv_direct.direction";
constexpr std::string_view FLOPS_TOKEN = "conv_direct.flops";

std::optional<ConvDirection> directionFor(const KernelDefinition& kernel)
{
    const auto value = kernel.tryGetMetadata("direction");
    const auto* direction = value.has_value() ? std::get_if<std::string>(&*value) : nullptr;
    if(direction == nullptr)
    {
        return std::nullopt;
    }
    if(*direction == "FWD")
    {
        return ConvDirection::FORWARD;
    }
    if(*direction == "BWD")
    {
        return ConvDirection::BACKWARD_DATA;
    }
    return std::nullopt;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context, ConvDirection direction)
{
    const auto problem
        = conv_direct::parseDirectProblem(context, direction, conv_naive::Fusion::EPILOGUE);
    if(!problem.has_value())
    {
        return std::nullopt;
    }
    BoundTokens bound;
    bound[std::string(X_TOKEN)] = problem->xUid;
    bound[std::string(W_TOKEN)] = problem->wUid;
    bound[std::string(Y_TOKEN)] = problem->yUid;
    bound[std::string(DTYPE_TOKEN)]
        = std::string(data_objects::EnumNameDataType(problem->base.dataType));
    bound[std::string(DIRECTION_TOKEN)]
        = std::string(direction == ConvDirection::FORWARD ? "FWD" : "BWD");
    const auto flops = pack_features::checkedMultiply(2, problem->base.multiplyAccumulates);
    if(flops.has_value())
    {
        bound[std::string(FLOPS_TOKEN)] = *flops;
    }
    return bound;
}

std::optional<BoundTokens> fwdGraphMatches(const MatchContext& context)
{
    return graphMatches(context, ConvDirection::FORWARD);
}

std::optional<BoundTokens> bwdGraphMatches(const MatchContext& context)
{
    return graphMatches(context, ConvDirection::BACKWARD_DATA);
}

/// The problem and config a kernel definition runs on @p context, or nullopt when the kernel
/// match declines.
struct Admitted
{
    DirectProblem problem;
    Config config;
    Plan plan;
};

std::optional<Admitted> admitted(const MatchContext& context, const KernelDefinition& kernel)
{
    const auto direction = directionFor(kernel);
    const auto config = conv_direct::configOf(kernel);
    const auto dtype = kernel.tryGetMetadata("dtype");
    const auto* dtypeName = dtype.has_value() ? std::get_if<std::string>(&*dtype) : nullptr;
    if(!direction.has_value() || !config.has_value() || dtypeName == nullptr)
    {
        return std::nullopt;
    }
    auto problem
        = conv_direct::parseDirectProblem(context, *direction, conv_naive::Fusion::EPILOGUE);
    if(!problem.has_value() || *dtypeName != data_objects::EnumNameDataType(problem->base.dataType)
       || !conv_direct::configRunsOn(*config, context.deviceProperties.gcnArchName))
    {
        return std::nullopt;
    }
    const auto& filter = problem->base.args.filter;
    if(config->kd != filter[0] || config->r != filter[1] || config->s != filter[2]
       || config->dil != problem->dilation)
    {
        return std::nullopt;
    }
    // Line configs take one-row images, and only they take 1-D graphs.
    if((config->line != 0 && !problem->oneRow) || (config->line == 0 && problem->spatialRank == 1))
    {
        return std::nullopt;
    }
    // The atom takes the graph's element type; three-bf16 (the CONV_DIRECT_*_TF32 engines' configs)
    // runs fp32 graphs on bf16 atoms.
    const auto element = conv_igemm::atomElement(config->atom);
    const auto wanted = conv_igemm::dataElement(problem->base.dataType);
    if(config->math)
    {
        if(wanted != "f32" || element != "bf16")
        {
            return std::nullopt;
        }
    }
    else if(element != "any" && element != wanted)
    {
        return std::nullopt;
    }
    const auto plan = conv_direct::planFor(*problem,
                                           *config,
                                           device_units::dispatchUnits(context.deviceProperties),
                                           device_units::xcdCount(context.deviceProperties));
    if(!plan.has_value())
    {
        return std::nullopt;
    }
    // Channels-first rows (cf 1) fetch whole 16-byte runs where the LDS DMA is 16 bytes (gfx950);
    // cf 2 takes the dword form there too.
    const int64_t operandBytes = config->math ? 2 : problem->elementBytes;
    if(config->rows && config->cf == 1
       && hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName)
                  .rfind("gfx95", 0)
              == 0
       && (problem->args.wi * operandBytes) % 16 != 0)
    {
        return std::nullopt;
    }
    return Admitted{*problem, *config, *plan};
}

/// Kernel-scoped applicability: the config's direction, dtype, filter and dilation are the graph's; its
/// atom runs on this device and its ship list names it; its channel vector divides the reduction
/// channels; and the planner fits the problem in its halo and launch limits.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    return admitted(context, kernel).has_value();
}

template <class Args>
const std::vector<KernelArgument>& signatureOf()
{
    static const std::vector<KernelArgument> s_signature{
        {"by_value", static_cast<uint32_t>(sizeof(Args)), 0, ""}};
    return s_signature;
}

/// The convolution's or the reduce's arguments, and a ConvEpiArgs after them when an epilogue is
/// fused. Only consulted for a pre-built kernel.
template <class Args>
const std::vector<KernelArgument>& signatureOf(bool fused)
{
    static const std::vector<KernelArgument> s_fused{
        {"by_value", static_cast<uint32_t>(sizeof(Args)), 0, ""},
        {"by_value", static_cast<uint32_t>(sizeof(ConvEpiArgs)), 0, ""}};
    return fused ? s_fused : signatureOf<Args>();
}

std::string elementTypeFor(data_objects::DataType dataType)
{
    switch(dataType)
    {
    case data_objects::DataType::FLOAT:
        return "float";
    case data_objects::DataType::HALF:
        return "_Float16";
    case data_objects::DataType::BFLOAT16:
        return "unsigned short";
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "conv_direct: unsupported element type");
    }
}

unsigned int auxBlocks(long long elements)
{
    return static_cast<unsigned int>(
        std::clamp<long long>((elements + AUX_BLOCK - 1) / AUX_BLOCK, 1, AUX_MAX_BLOCKS));
}

class PreparedConvDirect : public IngestorPreparedDispatch
{
public:
    PreparedConvDirect(IngestorKernelCode conv,
                       IngestorKernelCode format,
                       std::optional<IngestorKernelCode> splitInput,
                       std::optional<IngestorKernelCode> reduce,
                       std::array<std::optional<IngestorKernelCode>, 2> copies,
                       Admitted admitted)
        : _conv(std::move(conv))
        , _format(std::move(format))
        , _splitInput(std::move(splitInput))
        , _reduce(std::move(reduce))
        , _copies(std::move(copies))
        , _admitted(std::move(admitted))
    {
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _conv;
    }

    compilation::IRunnableKernel& conv(hipStream_t stream) const
    {
        return _conv.kernelForStream(stream);
    }
    compilation::IRunnableKernel& format(hipStream_t stream) const
    {
        return _format.kernelForStream(stream);
    }
    compilation::IRunnableKernel& splitInput(hipStream_t stream) const
    {
        return _splitInput->kernelForStream(stream);
    }
    compilation::IRunnableKernel& reduce(hipStream_t stream) const
    {
        return _reduce->kernelForStream(stream);
    }
    /// The staging copy of the forward-form input (0) or output (1).
    compilation::IRunnableKernel& copy(size_t operand, hipStream_t stream) const
    {
        return _copies[operand]->kernelForStream(stream);
    }
    const Admitted& admittedRun() const
    {
        return _admitted;
    }

private:
    IngestorKernelCode _conv;
    IngestorKernelCode _format;
    std::optional<IngestorKernelCode> _splitInput;
    std::optional<IngestorKernelCode> _reduce;
    std::array<std::optional<IngestorKernelCode>, 2> _copies;
    Admitted _admitted;
};

class ConvDirectDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    ConvDirectDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                              const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// The staged activations, the formatted weights, the three-bf16 input and the split-C
    /// partials of this config.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto run = admitted(context, kernel);
        return run.has_value() ? run->plan.workspaceBytes : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        auto run = admitted(context, kernel);
        const auto x = tryGetBoundInt(bound, X_TOKEN);
        const auto w = tryGetBoundInt(bound, W_TOKEN);
        const auto y = tryGetBoundInt(bound, Y_TOKEN);
        if(!run.has_value() || !x.has_value() || !w.has_value() || !y.has_value()
           || *x != run->problem.xUid || *w != run->problem.wUid || *y != run->problem.yUid)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "conv_direct dispatch was given a graph or config its matchers did not admit");
        }
        const auto& config = run->config;
        const auto& plan = run->plan;

        compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        const std::string element = elementTypeFor(run->problem.base.dataType);
        options.add("CONV_DIRECT_T", config.math ? std::string("unsigned short") : element);
        options.add("CONV_DIRECT_TO", config.math ? std::string("float") : element);
        options.add("CONV_DIRECT_MATH", std::string(config.math ? "1" : "0"));
        options.add("CONV_DIRECT_KD", std::to_string(config.kd));
        options.add("CONV_DIRECT_R", std::to_string(config.r));
        options.add("CONV_DIRECT_S", std::to_string(config.s));
        options.add("CONV_DIRECT_FMA", std::string(config.fma ? "1" : "0"));
        options.add("CONV_DIRECT_BC", std::to_string(config.bc));
        options.add("CONV_DIRECT_VEC", std::to_string(config.vec));
        options.add("CONV_DIRECT_RING", std::to_string(config.ring));
        // Defined only for problems past the default build's buffers, so every other graph
        // compiles the default build's code.
        if(plan.large)
        {
            options.add("K2_LARGE", std::string("1"));
        }
        if(config.fma)
        {
            options.add("CONV_DIRECT_TM", std::to_string(config.tm));
            options.add("CONV_DIRECT_TN", std::to_string(config.tn));
            options.add("CONV_DIRECT_NT", std::to_string(config.nt));
            options.add("CONV_DIRECT_THREADS", std::to_string(config.threads));
            options.add("CONV_DIRECT_PIPE", std::to_string(config.pipe));
        }
        else if(config.rows)
        {
            options.add("CONV_DIRECT_ROWS", std::string("1"));
            options.add("CONV_DIRECT_ATOM", std::string(config.kernelType));
            options.add("CONV_DIRECT_PW", std::to_string(config.pw));
            options.add("CONV_DIRECT_FN", std::to_string(config.fn));
            options.add("CONV_DIRECT_WP", std::to_string(config.wp));
            options.add("CONV_DIRECT_WQ", std::to_string(config.wq));
            options.add("CONV_DIRECT_WK", std::to_string(config.wk));
            options.add("CONV_DIRECT_UN", std::to_string(config.un));
            options.add("CONV_DIRECT_SPLIT", std::to_string(config.split));
            options.add("CONV_DIRECT_PP", std::to_string(config.pp));
            options.add("CONV_DIRECT_EPI", std::to_string(config.epi));
            options.add("CONV_DIRECT_CF", std::to_string(config.cf != 0 ? 1 : 0));
            if(config.dil != 1)
            {
                options.add("CONV_DIRECT_DIL", std::to_string(config.dil));
            }
            if(config.line != 0)
            {
                options.add("CONV_DIRECT_LINE", std::string("1"));
            }
            if(config.cf == 2)
            {
                // The dword-DMA, gather-transpose form on any MFMA part (even widths).
                options.add("K2R_DMA16", std::string("0"));
            }
        }
        else if(config.zring)
        {
            options.add("CONV_DIRECT_ZRING", std::string("1"));
            // Edge tiles only where an output plane is not whole tiles: the other graphs keep
            // the code without them.
            if(conv_direct::zringEdges(run->problem.args, config))
            {
                options.add("K2Z_EDGES", std::string("1"));
            }
            options.add("CONV_DIRECT_ATOM", std::string(config.kernelType));
            options.add("CONV_DIRECT_BM", std::to_string(config.bm));
            options.add("CONV_DIRECT_BN", std::to_string(config.bn));
            options.add("CONV_DIRECT_WM", std::to_string(config.wm));
            options.add("CONV_DIRECT_WN", std::to_string(config.wn));
        }
        else
        {
            options.add("CONV_DIRECT_ATOM", std::string(config.kernelType));
            options.add("CONV_DIRECT_BM", std::to_string(config.bm));
            options.add("CONV_DIRECT_BN", std::to_string(config.bn));
            options.add("CONV_DIRECT_WM", std::to_string(config.wm));
            options.add("CONV_DIRECT_WN", std::to_string(config.wn));
            options.add("CONV_DIRECT_BL", std::to_string(config.bl));
            options.add("CONV_DIRECT_SPLIT", std::to_string(config.split));
            if(config.cf != 0)
            {
                options.add("CONV_DIRECT_CF", std::to_string(config.cf));
            }
            // Defined only when set, so every other config compiles as before.
            if(config.xpf != 0)
            {
                options.add("CONV_DIRECT_XPF", std::to_string(config.xpf));
            }
            if(config.run != 0)
            {
                options.add("CONV_DIRECT_RUN", std::to_string(config.run));
            }
        }

        auto build = [&](std::string_view entry, const std::vector<KernelArgument>& signature) {
            KernelDefinition aux = kernel;
            aux.source.entryPoint = std::string(entry);
            return buildIngestorKernelCode(
                _kernelCompiler, _kpackLoader, context, aux, options, signature);
        };
        // The fused epilogue: in the convolution, and in the split-C reduce that writes the
        // output when the reduction is split. Fusion off adds no option, so the code is that of
        // an unfused build; the pre-passes and staging copies never take it.
        const bool fused = !run->problem.base.epilogue.empty();
        conv_epilogue::addEpilogueDefines(options, run->problem.base.epilogue);
        auto conv = buildIngestorKernelCode(
            _kernelCompiler, _kpackLoader, context, kernel, options, signatureOf<K2Args>(fused));
        conv.setBlockSize(static_cast<unsigned int>(config.blockThreads()), 1, 1);
        conv.setGridSize(plan.grid[0], plan.grid[1], plan.grid[2]);
        std::optional<IngestorKernelCode> reduce;
        if(config.split != 0)
        {
            reduce.emplace(build(REDUCE_ENTRY_POINT, signatureOf<K2ReduceArgs>(fused)));
            reduce->setBlockSize(AUX_BLOCK, 1, 1);
            reduce->setGridSize(auxBlocks(plan.outElems), 1, 1);
        }
        conv_epilogue::removeEpilogueDefines(options);

        auto format = build(FORMAT_ENTRY_POINT, signatureOf<K2FormatArgs>());
        format.setBlockSize(AUX_BLOCK, 1, 1);
        // The halo-tile format (k2FormatWeights) takes a run of ka elements per thread; the
        // three-bf16 formats one element per thread; the rows format one block per
        // K2R_FORMAT_TILES tiles of 16 fn x ka elements (k2rFormatWeights), but at least
        // K2R_FORMAT_MIN_BLOCKS blocks (one tile each) while there are tiles for them.
        long long formatThreads = plan.weightElems / config.ka;
        if(config.math)
        {
            formatThreads = plan.weightElems;
        }
        else if(config.rows)
        {
            const long long tileElems = 16LL * config.fn * config.ka;
            const long long tiles = (plan.weightElems + tileElems - 1) / tileElems;
            formatThreads = std::max((tiles + K2R_FORMAT_TILES - 1) / K2R_FORMAT_TILES,
                                     std::min<long long>(tiles, K2R_FORMAT_MIN_BLOCKS))
                            * AUX_BLOCK;
        }
        format.setGridSize(auxBlocks(formatThreads), 1, 1);

        std::optional<IngestorKernelCode> splitInput;
        if(config.math)
        {
            const auto& a = run->problem.args;
            splitInput.emplace(build(SPLIT_INPUT_ENTRY_POINT, signatureOf<K2SplitArgs>()));
            splitInput->setBlockSize(AUX_BLOCK, 1, 1);
            splitInput->setGridSize(
                auxBlocks(static_cast<long long>(a.n) * a.di * a.hi * a.wi * a.c), 1, 1);
        }
        std::array<std::optional<IngestorKernelCode>, 2> copies;
        const std::array<const Staging*, 2> stagings{&run->problem.in, &run->problem.out};
        for(size_t i = 0; i < stagings.size(); ++i)
        {
            if(!stagings[i]->needed || config.cf != 0)
            {
                continue;
            }
            const bool transpose = stagings[i]->transpose;
            auto copy = transpose
                            ? build(TRANSPOSE_ENTRY_POINT, signatureOf<ConvIgemmTransposeArgs>())
                            : build(COPY_ENTRY_POINT, signatureOf<ConvIgemmCopyArgs>());
            long long blocks = 0;
            if(transpose)
            {
                // One block per tile of each image.
                const auto& t = stagings[i]->transposeArgs;
                constexpr long long TILE = CONV_IGEMM_TRANSPOSE_TILE;
                blocks = (t.cols + TILE - 1) / TILE * ((t.rows + TILE - 1) / TILE) * t.batches;
                if(blocks * AUX_BLOCK > std::numeric_limits<uint32_t>::max())
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                        "conv_direct staging transpose exceeds the launch grid");
                }
            }
            else
            {
                blocks = auxBlocks(stagings[i]->copy.total);
            }
            copy.setBlockSize(AUX_BLOCK, 1, 1);
            copy.setGridSize(static_cast<unsigned int>(blocks), 1, 1);
            copies[i].emplace(std::move(copy));
        }
        return std::make_unique<PreparedConvDirect>(std::move(conv),
                                                    std::move(format),
                                                    std::move(splitInput),
                                                    std::move(reduce),
                                                    std::move(copies),
                                                    std::move(*run));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& dispatch = dynamic_cast<const PreparedConvDirect&>(prepared);
        const auto& run = dispatch.admittedRun();
        const auto& problem = run.problem;
        const auto& plan = run.plan;
        const auto& config = run.config;
        if(plan.workspaceBytes > 0 && workspace == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           "conv_direct needs its workspace");
        }
        auto* x = hipdnn_plugin_sdk::findDeviceBuffer(problem.xUid, deviceBuffers, numDeviceBuffers)
                      .ptr;
        auto* w = hipdnn_plugin_sdk::findDeviceBuffer(problem.wUid, deviceBuffers, numDeviceBuffers)
                      .ptr;
        auto* y = hipdnn_plugin_sdk::findDeviceBuffer(problem.yUid, deviceBuffers, numDeviceBuffers)
                      .ptr;
        const auto stream = handle.getStream();
        const bool forward = problem.direction == ConvDirection::FORWARD;
        auto* base = static_cast<char*>(workspace);
        // The forward form's input (x, or dy) and output (y, or dx), as the graph holds them.
        const std::array<void*, 2> graph{forward ? x : y, forward ? y : x};
        const std::array<const Staging*, 2> stagings{&problem.in, &problem.out};
        std::array<void*, 2> operand = graph;
        auto stage = [&](size_t i, bool in) {
            char* staged = base + stagings[i]->workspaceOffset;
            void* src = in ? graph[i] : staged;
            void* dst = in ? staged : graph[i];
            if(stagings[i]->transpose)
            {
                ConvIgemmTransposeArgs args = stagings[i]->transposeArgs;
                args.src = src;
                args.dst = dst;
                dispatch.copy(i, stream).launch(stream, args);
            }
            else
            {
                ConvIgemmCopyArgs args = stagings[i]->copy;
                args.src = src;
                args.dst = dst;
                dispatch.copy(i, stream).launch(stream, args);
            }
        };
        // Channels-first configs read and write the graph's activations in place.
        const bool staged = config.cf == 0;
        for(size_t i = 0; i < stagings.size(); ++i)
        {
            if(staged && stagings[i]->needed)
            {
                operand[i] = base + stagings[i]->workspaceOffset;
            }
        }
        if(staged && stagings[0]->needed)
        {
            stage(0, true);
        }

        // The weights, in the order this config reads.
        K2FormatArgs fmt{};
        fmt.w = w;
        fmt.wf = base + plan.weightOffset;
        for(size_t i = 0; i < 5; ++i)
        {
            fmt.wStrides[i] = problem.wStrides[i];
        }
        const auto& a = problem.base.args;
        fmt.k0 = static_cast<int>(a.k);
        fmt.c0 = static_cast<int>(a.c);
        fmt.kd = config.kd;
        fmt.r = config.r;
        fmt.s = config.s;
        fmt.kpad = plan.args.kpad;
        fmt.cpad = plan.cpad;
        fmt.ka = config.ka;
        fmt.backward = forward ? 0 : 1;
        fmt.flip = problem.flip;
        dispatch.format(stream).launch(stream, fmt);

        K2Args args = plan.args;
        args.x = operand[0];
        args.w = base + plan.weightOffset;
        args.y = operand[1];
        if(config.math)
        {
            K2SplitArgs split{};
            split.x = operand[0];
            split.xs = base + plan.splitInputOffset;
            split.pixels = static_cast<long long>(problem.args.n) * problem.args.di
                           * problem.args.hi * problem.args.wi;
            split.c = problem.args.c;
            dispatch.splitInput(stream).launch(stream, split);
            args.x = split.xs;
        }
        args.ws = config.split != 0 ? reinterpret_cast<float*>(base + plan.partialOffset) : nullptr;
        const bool fused = !problem.base.epilogue.empty();
        if(fused)
        {
            // The reduce writes the channels-last output: channel = offset % k.
            const ConvEpiArgs epiArgs = conv_epilogue::epilogueArgs(
                problem.base.epilogue, deviceBuffers, numDeviceBuffers, 1, problem.args.k);
            dispatch.conv(stream).launch(stream, args, epiArgs);
            if(config.split != 0)
            {
                K2ReduceArgs reduce{args.ws, operand[1], plan.outElems, args.splits, 0};
                dispatch.reduce(stream).launch(stream, reduce, epiArgs);
            }
        }
        else
        {
            dispatch.conv(stream).launch(stream, args);
            if(config.split != 0)
            {
                K2ReduceArgs reduce{args.ws, operand[1], plan.outElems, args.splits, 0};
                dispatch.reduce(stream).launch(stream, reduce);
            }
        }
        if(staged && stagings[1]->needed)
        {
            stage(1, false);
        }
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

compilation::KpackModuleCache& convDirectKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

const ConvDirectDispatchHandler& convDirectDispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(convDirectKpackModuleCache());
    static const ConvDirectDispatchHandler s_dispatchHandler(s_kernelCompiler, s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void registerConvDirectSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(FWD_GRAPH_MATCHER_SYMBOL), &fwdGraphMatches);
    scope.add(std::string(BWD_GRAPH_MATCHER_SYMBOL), &bwdGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(DISPATCH_SYMBOL), &convDirectDispatchHandler());
}

void resetConvDirectModuleCache()
{
    convDirectKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
