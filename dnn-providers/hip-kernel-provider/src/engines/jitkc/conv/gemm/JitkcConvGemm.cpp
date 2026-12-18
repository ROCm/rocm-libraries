// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"
#include "engines/jitkc/conv/common/JitkcConvXf32.hpp"
#include "engines/jitkc/conv/gemm/JitkcConvGemm.hpp"

/**
 * @file JitkcConvGemm.cpp
 * @brief jitkc:conv_gemm_fwd and jitkc:conv_gemm_bwd: 1x1, stride-1, unpadded, ungrouped
 *        convolutions forward and backward data as one GEMM (src/engines/jitkc/conv/gemm/kernels/conv_gemm),
 *        with the fixed-order split-K reduce (conv_split_reduce) on under-filled grids, and their
 *        TF32-class siblings jitkc:conv_gemm_{fwd,bwd}_tf32 (bf16x3, every GPU) and _xf32 (xf32,
 *        gfx942, opt-in: HIP_KERNEL_PROVIDER_JITKC_CONV_XF32), whose descriptors declare tensor_core. JIT only; the descriptors come from `jitkc hipdnn` at build
 *        time (conv_gemm/hkp_engine.cmake).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr int64_t MAX_SPLITS = 16;
constexpr int64_t MAX_PARTIAL_BYTES = int64_t{1} << 30;
constexpr int64_t PARTIAL_BYTES = 4;
constexpr int64_t INT31 = 2147483647;
/// Rows the kernel's tile arithmetic may run past the positions (its largest tile, doubled).
constexpr int64_t POSITION_SLACK = 512;
constexpr int64_t REDUCE_DEPTH = 4;
/// The split reduce adds the splits one after the other (deterministic).
constexpr int64_t REDUCE_GROUPS = 1;
constexpr int64_t STREAM_K_HEADER = 256;
/// conv_tf32_split's block patterns (2 bits a block: 0 hi, 1 lo, 2 hi with infinities zeroed).
constexpr int64_t SPLIT_PATTERN_ACTIVATION = 0 | (2 << 2) | (1 << 4); ///< [hi | hi' | lo]
constexpr int64_t SPLIT_PATTERN_FILTER = 0 | (1 << 2) | (2 << 4); ///< [hi | lo | hi']
constexpr int64_t SPLIT_PARTS = 3;
constexpr int64_t BF16_BYTES = 2;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t alignUp(int64_t value, int64_t multiple)
{
    return divUp(value, multiple) * multiple;
}

/// Bytes of an operand element as the kernel reads it (bf16x3: the bf16 parts).
int64_t operandBytesOf(const GemmConfig& config)
{
    const bool parts = config.math == "bf16x3" && config.operands != "f32";
    return config.dtype == "f32" && !parts ? 4 : 2;
}

std::optional<int64_t> intField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    if(const auto* i = std::get_if<int64_t>(&*value))
    {
        return *i;
    }
    return std::nullopt;
}

std::optional<std::string> stringField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    if(const auto* s = std::get_if<std::string>(&*value))
    {
        return *s;
    }
    return std::nullopt;
}

using Extents = std::array<int64_t, TENSOR_DIMS>;

/// True when @p strides (n, c, d, h, w) are packed in @p order (innermost first) for @p extents;
/// extent-1 axes may carry any stride.
bool packedInOrder(const Strides& strides,
                   const Extents& extents,
                   const std::array<size_t, TENSOR_DIMS>& order)
{
    int64_t expected = 1;
    for(const size_t axis : order)
    {
        if(extents.at(axis) != 1 && strides.at(axis) != expected)
        {
            return false;
        }
        expected *= extents.at(axis);
    }
    return true;
}

constexpr std::array<size_t, TENSOR_DIMS> CHANNELS_LAST_ORDER{1, 4, 3, 2, 0};
constexpr std::array<size_t, TENSOR_DIMS> CHANNELS_FIRST_ORDER{4, 3, 2, 1, 0};

Extents xExtents(const ConvProblem& problem)
{
    return {problem.n, problem.c, problem.in[0], problem.in[1], problem.in[2]};
}

Extents yExtents(const ConvProblem& problem)
{
    return {problem.n, problem.k, problem.out[0], problem.out[1], problem.out[2]};
}

/// Packed strides of @p extents (n, c, d, h, w) in @p order (innermost first).
Strides packedStrides(const Extents& extents, const std::array<size_t, TENSOR_DIMS>& order)
{
    Strides strides{};
    int64_t running = 1;
    for(const size_t axis : order)
    {
        strides.at(axis) = running;
        running *= extents.at(axis);
    }
    return strides;
}

int64_t spatialOf(const ConvProblem& problem)
{
    return problem.in[0] * problem.in[1] * problem.in[2];
}

/// The GEMM's extents in the kernel's terms.
struct GemmShape
{
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t red = 0;
    int64_t outChannels = 0;
    int64_t spatial = 0;
};

GemmShape gemmShapeOf(const ConvProblem& problem, GemmLayout layout)
{
    GemmShape shape;
    const bool forward = problem.direction == ConvDirection::FORWARD;
    shape.outChannels = forward ? problem.k : problem.c;
    shape.red = forward ? problem.c : problem.k;
    shape.spatial = spatialOf(problem);
    const int64_t positions = problem.n * shape.spatial;
    shape.rows = layout == GemmLayout::CHANNELS_LAST ? positions : shape.outChannels;
    shape.cols = layout == GemmLayout::CHANNELS_LAST ? shape.outChannels : positions;
    return shape;
}

/// The partials of one split keep within the kernel's 32-bit window offsets (the descriptor's
/// window applicability at split 1).
bool partialWindowFits(const GemmShape& shape, GemmLayout layout, const GemmConfig& config)
{
    if(layout == GemmLayout::CHANNELS_LAST)
    {
        return config.bm * shape.outChannels * PARTIAL_BYTES < INT31;
    }
    return (divUp(config.bn, shape.spatial) + 1) * shape.outChannels * shape.spatial * PARTIAL_BYTES
           < INT31;
}

} // namespace

std::optional<GemmLayout> gemmLayoutOf(const ConvProblem& problem)
{
    const auto x = xExtents(problem);
    const auto y = yExtents(problem);
    if(packedInOrder(problem.xStrides, x, CHANNELS_LAST_ORDER)
       && packedInOrder(problem.yStrides, y, CHANNELS_LAST_ORDER))
    {
        return GemmLayout::CHANNELS_LAST;
    }
    if(packedInOrder(problem.xStrides, x, CHANNELS_FIRST_ORDER)
       && packedInOrder(problem.yStrides, y, CHANNELS_FIRST_ORDER))
    {
        return GemmLayout::CHANNELS_FIRST;
    }
    return std::nullopt;
}

std::string gemmAdmits(const ConvProblem& problem)
{
    if(problem.groups != 1)
    {
        return "a grouped convolution";
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.filter.at(axis) != 1)
        {
            return "a filter larger than 1x1";
        }
        if(problem.stride.at(axis) != 1)
        {
            return "a stride other than 1";
        }
        if(problem.prePadding.at(axis) != 0 || problem.postPadding.at(axis) != 0)
        {
            return "padding";
        }
    }
    if(!gemmLayoutOf(problem).has_value())
    {
        return "x and y are not both packed channels-last or both packed channels-first";
    }
    // The 1x1 filter K x C (KCRS and KRSC are the same layout): the k and c strides only.
    if((problem.k != 1 && problem.wStrides[0] != problem.c)
       || (problem.c != 1 && problem.wStrides[1] != 1))
    {
        return "the filter is not packed K x C";
    }
    if(problem.n * spatialOf(problem) >= INT31 - POSITION_SLACK)
    {
        return "more positions than 31 bits hold";
    }
    return {};
}

std::optional<GemmConfig> gemmConfigOf(const KernelDefinition& kernel)
{
    const auto dtype = stringField(kernel, "dtype");
    if(!dtype.has_value())
    {
        return std::nullopt;
    }
    GemmConfig config;
    config.dtype = *dtype;
    config.math = stringField(kernel, "math").value_or(config.math);
    config.operands = stringField(kernel, "operands").value_or(config.operands);
    config.atom = stringField(kernel, "atom").value_or(config.atom);
    config.bm = intField(kernel, "bm").value_or(config.bm);
    config.bn = intField(kernel, "bn").value_or(config.bn);
    config.bk = intField(kernel, "bk").value_or(config.bk);
    config.wm = intField(kernel, "wm").value_or(config.wm);
    config.wn = intField(kernel, "wn").value_or(config.wn);
    config.stages = intField(kernel, "stages").value_or(config.stages);
    config.split = intField(kernel, "split").value_or(config.split);
    config.chunk = intField(kernel, "chunk").value_or(config.chunk);
    if(config.bm < 1 || config.bn < 1 || config.bk < 1)
    {
        return std::nullopt;
    }
    return config;
}

int64_t gemmVectorFor(int64_t extent, int64_t elementBytes)
{
    int64_t vec = 16 / elementBytes;
    while(vec > 1 && extent % vec != 0)
    {
        vec /= 2;
    }
    return vec;
}

int64_t gemmSplitsFor(const ConvProblem& problem,
                      const GemmConfig& config,
                      const DeviceProperties& device)
{
    const auto layout = gemmLayoutOf(problem);
    const int64_t units = device_units::dispatchUnits(device);
    if(!layout.has_value() || units < 1)
    {
        return 1;
    }
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName);
    const bool wgps = device_units::reportsWorkgroupProcessors(arch);
    const bool gfx1250 = arch == "gfx1250";
    const int64_t blocksPerUnit = wgps || gfx1250 ? 1 : 2;
    int64_t minIterations = wgps ? 64 : 2;
    if(gfx1250)
    {
        minIterations = 8;
    }
    const auto shape = gemmShapeOf(problem, *layout);
    const int64_t tiles = divUp(shape.rows, config.bm) * divUp(shape.cols, config.bn);
    const int64_t wanted = units * blocksPerUnit;
    if(tiles >= wanted)
    {
        return 1;
    }
    const int64_t steps = divUp(shape.red, config.bk);
    int64_t splits = std::min({divUp(wanted, tiles), steps / minIterations, MAX_SPLITS});
    if(splits < 2 || !partialWindowFits(shape, *layout, config))
    {
        return 1;
    }
    // Every split with work: the kernel's kper (k-steps a split, a multiple of the prefetch
    // depth) over the reduction.
    const int64_t depth = config.stages == 1 ? 2 : 1;
    splits = divUp(steps, alignUp(divUp(steps, splits), depth));
    const int64_t outElems = problem.n * shape.outChannels * shape.spatial;
    while(splits > 1 && splits * outElems * PARTIAL_BYTES > MAX_PARTIAL_BYTES)
    {
        --splits;
    }
    return splits < 2 ? 1 : splits;
}

GemmRaster gemmRasterFor(const ConvProblem& problem,
                         const GemmConfig& config,
                         const DeviceProperties& device,
                         int64_t splits)
{
    GemmRaster raster;
    const auto layout = gemmLayoutOf(problem);
    const int64_t units = device_units::dispatchUnits(device);
    if(!layout.has_value() || units < 1)
    {
        return raster;
    }
    const int64_t xcds = std::max(1, device_units::xcdCount(device));
    raster.xcds = splits == 1 ? xcds : 1;
    // One L2's tiles in flight (about one a unit of its XCD) as a block of g row tiles x W / g column tiles reads
    // g A panels of bm rows and W / g B panels of bn columns: fewest bytes at g = sqrt(W bn / bm).
    const double perL2 = static_cast<double>(units) / static_cast<double>(xcds);
    const auto side = static_cast<int64_t>(std::lround(
        std::sqrt(perL2 * static_cast<double>(config.bn) / static_cast<double>(config.bm))));
    const int64_t tilesR = divUp(gemmShapeOf(problem, *layout).rows, config.bm);
    raster.group = std::clamp<int64_t>(side, 1, std::max<int64_t>(tilesR, 1));
    return raster;
}

std::optional<GemmStreamK>
    gemmStreamKOf(const ConvProblem& problem, const GemmConfig& config, const std::string& arch)
{
    // The largest CU count of a target's devices (gfx90a: MI250X's 110 a die; gfx942: MI300X /
    // MI325X 304; gfx950: MI355X 256) and its LDS a CU. Bounds only the workspace: a device with
    // more slots splits the units that fit (same bits either way).
    int64_t maxUnits = 0;
    int64_t ldsPerUnit = int64_t{64} << 10;
    if(arch == "gfx90a")
    {
        maxUnits = 110;
    }
    else if(arch == "gfx942")
    {
        maxUnits = 304;
    }
    else if(arch == "gfx950")
    {
        maxUnits = 256;
        ldsPerUnit = int64_t{160} << 10;
    }
    const auto layout = gemmLayoutOf(problem);
    if(maxUnits == 0 || !layout.has_value() || config.chunk != 1 || config.split != 0
       || config.dtype != "f32" || config.atom != "mma" || config.stages != 2)
    {
        return std::nullopt;
    }
    const auto shape = gemmShapeOf(problem, *layout);
    constexpr int64_t DEPTH = 2;
    constexpr int64_t NCHUNK = 8;
    constexpr int64_t CHUNK_MIN = 4;
    const int64_t kper = alignUp(divUp(shape.red, config.bk), DEPTH);
    const int64_t chunk = alignUp(std::max(divUp(kper, NCHUNK), CHUNK_MIN), DEPTH);
    GemmStreamK streamK;
    streamK.nchunks = divUp(kper, chunk);
    streamK.tiles = divUp(shape.rows, config.bm) * divUp(shape.cols, config.bn);
    if(streamK.nchunks < 2 || streamK.tiles < 1)
    {
        return std::nullopt;
    }
    streamK.tileBytes = config.bm * config.bn * PARTIAL_BYTES;
    streamK.reduceGroups = config.bm * config.bn / (config.wm * config.wn * 64 * 4);
    // The descriptor's LDS, two stages: rows padded by its pad (f32 and xf32 MMA 2, bf16x3's bf16
    // tile 8), k-major by its kpad (16; gfx950 bf16 tiles up to 64, the LDS model's pad).
    // bf16x3 with operands f32: 3 x bk bf16 columns a row.
    const bool parts = config.math == "bf16x3";
    const int64_t pad = parts ? 8 : 2;
    const int64_t kpad = parts && arch == "gfx950" ? 64 : 16;
    const int64_t lk = parts && config.operands == "f32" ? 3 * config.bk : config.bk;
    const int64_t ldsBytes = config.stages * (parts ? BF16_BYTES : 4)
                             * (std::max(config.bm * (lk + pad), lk * (config.bm + kpad))
                                + std::max(config.bn * (lk + pad), lk * (config.bn + kpad)));
    constexpr int64_t MAX_WAVES_A_UNIT = 32;
    const int64_t perUnit = std::max(
        int64_t{1}, std::min(ldsPerUnit / ldsBytes, MAX_WAVES_A_UNIT / (config.wm * config.wn)));
    // The region: the header, then per tail tile nchunks - nchunks / c + 1 partial tiles, for a tail of at most
    // slots / c tiles (c >= 2 pieces a tile): the largest over c of the target's largest slot count.
    const int64_t maxSlots = maxUnits * perUnit;
    int64_t tilesNeeded = 0;
    for(int64_t c = 2; c <= streamK.nchunks; ++c)
    {
        tilesNeeded
            = std::max(tilesNeeded, maxSlots / c * (streamK.nchunks - streamK.nchunks / c + 1));
    }
    streamK.regionBytes = STREAM_K_HEADER + tilesNeeded * streamK.tileBytes;
    return streamK;
}

RuntimeSchedule gemmStreamKSchedule(const GemmStreamK& streamK, const RuntimeDevice& device)
{
    RuntimeSchedule schedule;
    schedule.launches.resize(3);
    const auto off = [&](const std::string& why) {
        schedule.launches[0] = RuntimeLaunch{};
        schedule.launches[1].run = false;
        schedule.launches[2].run = false;
        schedule.decision = "conv_gemm Stream-K off: " + why;
        return schedule;
    };
    const bool chunked = !device.notes.empty() && device.notes[0].is_object()
                         && device.notes[0].contains("conv_gemm.stream_k")
                         && device.notes[0]["conv_gemm.stream_k"].is_object();
    if(!chunked)
    {
        return off("the tile is not chunked");
    }
    const int64_t perUnit = device.workgroupsPerUnit.empty() ? 0 : device.workgroupsPerUnit[0];
    if(perUnit < 1 || device.computeUnits < 1)
    {
        return off("no occupancy for this target");
    }
    const int64_t slots = device.computeUnits * perUnit;
    const int64_t full = streamK.tiles / slots;
    const int64_t tail = streamK.tiles - full * slots;
    const std::string facts = std::to_string(streamK.tiles) + " tiles, " + std::to_string(slots)
                              + " slots (" + std::to_string(device.computeUnits) + " CUs x "
                              + std::to_string(perUnit) + "), " + std::to_string(tail)
                              + " in the last round";
    if(tail == 0)
    {
        return off(facts + ": full rounds");
    }
    // Pieces a tail tile: as many as one piece-round of the slots allows, at most the chunks; at least 2.
    const int64_t pieces = std::min(streamK.nchunks, slots / tail);
    if(pieces < 2)
    {
        return off(facts + ": the last round is over half full");
    }
    const int64_t prefix = streamK.nchunks / pieces;
    const int64_t partials = streamK.nchunks - prefix + 1;
    if(STREAM_K_HEADER + tail * partials * streamK.tileBytes > streamK.regionBytes)
    {
        return off(facts + ": " + std::to_string(tail * partials)
                   + " partial tiles past the workspace region");
    }
    const int64_t longest = divUp(streamK.nchunks, pieces);
    const int64_t dataParallel = streamK.tiles - tail;
    schedule.launches[0].run = dataParallel > 0;
    if(dataParallel > 0)
    {
        schedule.launches[0].grid = std::array<int64_t, 3>{dataParallel, 1, 1};
    }
    schedule.launches[1].grid = std::array<int64_t, 3>{tail, pieces, 1};
    schedule.launches[2].grid = std::array<int64_t, 3>{tail * streamK.reduceGroups, 1, 1};
    schedule.decision = "conv_gemm Stream-K on: " + facts + "; " + std::to_string(pieces)
                        + " pieces a tile of " + std::to_string(streamK.nchunks) + " chunks ("
                        + std::to_string(prefix) + " in the prefix), "
                        + std::to_string(tail * partials) + " partial tiles; the tail takes "
                        + std::to_string(longest) + " of " + std::to_string(streamK.nchunks)
                        + " chunks of a round";
    return schedule;
}

namespace
{

/// The problem the bf16x3 kernel computes: the reduction channels (C forward, K backward data)
/// tripled, the activations and the filter packed in @p layout (the split parts are).
ConvProblem tripledReduction(const ConvProblem& problem, GemmLayout layout)
{
    ConvProblem tripled = problem;
    if(problem.direction == ConvDirection::FORWARD)
    {
        tripled.c *= SPLIT_PARTS;
    }
    else
    {
        tripled.k *= SPLIT_PARTS;
    }
    const auto& order
        = layout == GemmLayout::CHANNELS_LAST ? CHANNELS_LAST_ORDER : CHANNELS_FIRST_ORDER;
    tripled.xStrides = packedStrides(xExtents(tripled), order);
    tripled.yStrides = packedStrides(yExtents(tripled), order);
    tripled.wStrides = {tripled.c, 1, tripled.c, tripled.c, tripled.c};
    return tripled;
}

ConvPlan gemmPlanOn(const ConvProblem& problem,
                    const MatchContext& context,
                    const GemmConfig& config,
                    GemmLayout layout,
                    std::string* why)
{
    const auto decline = [why](const char* reason) {
        if(why != nullptr)
        {
            *why = reason;
        }
        return ConvPlan{};
    };
    const bool forward = problem.direction == ConvDirection::FORWARD;
    const bool channelsLast = layout == GemmLayout::CHANNELS_LAST;
    const int64_t elementBytes = operandBytesOf(config);
    const auto shape = gemmShapeOf(problem, layout);

    // Vector widths: each operand loads along its contiguous axis, which its width divides
    // (the descriptor's adiv / bdiv). A: the activation's reduction channels (cl), else the
    // filter along C; B: the filter along C (cl), else the positions of an image.
    const int64_t va = gemmVectorFor(channelsLast ? shape.red : problem.c, elementBytes);
    const int64_t vb = gemmVectorFor(channelsLast ? problem.c : shape.spatial, elementBytes);

    int64_t splits = 1;
    if(config.split != 0)
    {
        splits = gemmSplitsFor(problem, config, context.deviceProperties);
        if(splits < 2)
        {
            return decline("the split-K plan does not split this problem");
        }
    }

    ConvPlan plan;
    const int64_t outElems = problem.n * shape.outChannels * shape.spatial;
    if(splits > 1)
    {
        plan.workspace.push_back({"partials", splits * outElems * PARTIAL_BYTES});
    }
    ConvLaunch main;
    main.label = "main";
    main.knobs = {{"layout", std::string(channelsLast ? "cl" : "cf")}, {"va", va}, {"vb", vb}};
    const auto raster = gemmRasterFor(problem, config, context.deviceProperties, splits);
    main.ints = {{"splits", splits}, {"xcds", raster.xcds}, {"group", raster.group}};
    const ConvOperand output = forward ? ConvOperand::Y : ConvOperand::X;
    const std::string outRegion = splits > 1 ? "partials" : "";
    main.pointers = {PointerBinding{"x", ConvOperand::X, forward ? "" : outRegion},
                     PointerBinding{"w", ConvOperand::W, {}},
                     PointerBinding{"y", ConvOperand::Y, forward ? outRegion : ""}};
    plan.launches.push_back(main);
    if(splits < 2)
    {
        // Stream-K tail (DESIGN.md): unit and reduce stages of the same UKD, scheduled at execute.
        const auto streamK = gemmStreamKOf(problem,
                                           config,
                                           std::string(hipdnn_plugin_sdk::stripArchFeatures(
                                               context.deviceProperties.gcnArchName)));
        if(!streamK.has_value())
        {
            return plan;
        }
        plan.workspace.push_back({"sk_partials", streamK->regionBytes});
        ConvLaunch unit = main;
        unit.label = "sk_unit";
        unit.knobs["stage"] = std::string("unit");
        unit.pointers = {PointerBinding{"x", ConvOperand::X, forward ? "" : "sk_partials"},
                         PointerBinding{"w", ConvOperand::W, {}},
                         PointerBinding{"y", ConvOperand::Y, forward ? "sk_partials" : ""}};
        ConvLaunch reduce = main;
        reduce.label = "sk_reduce";
        reduce.knobs["stage"] = std::string("reduce");
        // The partials through the read activation's param; the output on the graph's tensor.
        reduce.pointers = {PointerBinding{"x", ConvOperand::X, forward ? "sk_partials" : ""},
                           PointerBinding{"w", ConvOperand::W, {}},
                           PointerBinding{"y", ConvOperand::Y, forward ? "" : "sk_partials"}};
        plan.launches.push_back(unit);
        plan.launches.push_back(reduce);
        plan.epilogueLaunches = {EpilogueLaunch{0}, EpilogueLaunch{2}};
        plan.runtime = [sk = *streamK](const RuntimeDevice& device) {
            return gemmStreamKSchedule(sk, device);
        };
        return plan;
    }

    // The fixed-order reduce: the partials are laid out like the packed output, so it walks the
    // output in its own order, straight into its strides, applying a fused epilogue.
    ConvLaunch reduce;
    reduce.label = "reduce";
    reduce.auxiliary = "conv_split_reduce";
    reduce.knobs = {{"otype", config.dtype},
                    {"groups", REDUCE_GROUPS},
                    {"blend", false},
                    {"depth", REDUCE_DEPTH}};
    reduce.pointers
        = {PointerBinding{"partial", output, "partials"}, PointerBinding{"y", output, {}}};
    const auto& s = forward ? problem.yStrides : problem.xStrides;
    const int64_t d = problem.in[0];
    const int64_t h = problem.in[1];
    const int64_t w = problem.in[2];
    EpilogueHook hook;
    if(channelsLast)
    {
        reduce.ints = {{"e0", 1},
                       {"e1", problem.n},
                       {"e2", d},
                       {"e3", h},
                       {"e4", w},
                       {"e5", shape.outChannels},
                       {"slab", outElems},
                       {"splits", splits},
                       {"y_s0", 0},
                       {"y_s1", s[0]},
                       {"y_s2", s[2]},
                       {"y_s3", s[3]},
                       {"y_s4", s[4]},
                       {"y_s5", s[1]}};
        hook = EpilogueHook{"y", {"i1", "i5", "i2", "i3", "i4"}, "i64"};
    }
    else
    {
        reduce.ints = {{"e0", 1},
                       {"e1", problem.n},
                       {"e2", shape.outChannels},
                       {"e3", d},
                       {"e4", h},
                       {"e5", w},
                       {"slab", outElems},
                       {"splits", splits},
                       {"y_s0", 0},
                       {"y_s1", s[0]},
                       {"y_s2", s[1]},
                       {"y_s3", s[2]},
                       {"y_s4", s[3]},
                       {"y_s5", s[4]}};
        hook = EpilogueHook{"y", {"i1", "i2", "i3", "i4", "i5"}, "i64"};
    }
    // Without a fused epilogue the packed output is one run indexed like the partials: the
    // shared rule walks it in full-lane rows (the sums keep their order).
    splitReduceFullLaneRows(reduce, !problem.epilogue.empty());
    reduce.floats = {{"alpha", 1.0}, {"beta", 0.0}};
    plan.launches.push_back(reduce);
    plan.epilogueLaunches.emplace_back(plan.launches.size() - 1, 0, hook);
    return plan;
}

/// bf16x3: conv_tf32_split writes the read activation and the filter as three bf16 parts along
/// the reduction (packed in the graph's layout: [pos][3r], [n][3r][s]; the filter [K][3C] forward,
/// [3K][C] backward data), then @p plan (built on the tripled problem) runs on the parts: its
/// conv_gemm launches read them and take the tripled channel count.
void splitOperands(ConvPlan& plan, const ConvProblem& problem, GemmLayout layout)
{
    const bool forward = problem.direction == ConvDirection::FORWARD;
    const int64_t red = forward ? problem.c : problem.k;
    const int64_t positions = problem.n * spatialOf(problem);
    const std::string readParam = forward ? "x" : "y";
    for(auto& launch : plan.launches)
    {
        if(!launch.auxiliary.empty())
        {
            continue;
        }
        launch.ints.emplace_back(forward ? "C" : "K", red * SPLIT_PARTS);
        for(auto& binding : launch.pointers)
        {
            if(!binding.region.empty())
            {
                continue;
            }
            if(binding.param == readParam)
            {
                binding.region = "xsplit";
            }
            else if(binding.param == "w")
            {
                binding.region = "wsplit";
            }
        }
    }
    plan.workspace.push_back({"xsplit", positions * red * SPLIT_PARTS * BF16_BYTES});
    plan.workspace.push_back({"wsplit", problem.k * problem.c * SPLIT_PARTS * BF16_BYTES});
    ConvLaunch split;
    split.label = "split";
    split.auxiliary = "conv_tf32_split";
    split.pointers = {{"a_src", forward ? ConvOperand::X : ConvOperand::Y},
                      {"a_dst", {}, "xsplit"},
                      {"b_src", ConvOperand::W},
                      {"b_dst", {}, "wsplit"}};
    const bool channelsLast = layout == GemmLayout::CHANNELS_LAST;
    split.ints = {{"a_outer", channelsLast ? positions : problem.n},
                  {"a_groups", 1},
                  {"a_cg", red},
                  {"a_inner", channelsLast ? 1 : spatialOf(problem)},
                  {"a_pattern", SPLIT_PATTERN_ACTIVATION},
                  {"b_outer", forward ? problem.k : 1},
                  {"b_groups", 1},
                  {"b_cg", forward ? problem.c : problem.k},
                  {"b_inner", forward ? 1 : problem.c},
                  {"b_pattern", SPLIT_PATTERN_FILTER}};
    plan.launches.insert(plan.launches.begin(), split);
    for(auto& epilogue : plan.epilogueLaunches)
    {
        ++epilogue.launch;
    }
    if(plan.runtime)
    {
        // The Stream-K schedule sees the launches after the split; the split always runs.
        plan.runtime = [inner = plan.runtime](const RuntimeDevice& device) {
            RuntimeDevice after = device;
            if(!after.workgroupsPerUnit.empty())
            {
                after.workgroupsPerUnit.erase(after.workgroupsPerUnit.begin());
            }
            if(!after.notes.empty())
            {
                after.notes.erase(after.notes.begin());
            }
            auto schedule = inner(after);
            schedule.launches.insert(schedule.launches.begin(), RuntimeLaunch{});
            return schedule;
        };
    }
}

} // namespace

bool gemmSplitsInRegisters(std::string_view arch)
{
    return arch.substr(0, 5) == "gfx11" || arch.substr(0, 6) == "gfx120";
}

ConvPlan gemmPlan(const ConvProblem& problem,
                  const MatchContext& context,
                  const KernelDefinition& kernel,
                  std::string* why)
{
    const auto config = gemmConfigOf(kernel);
    const auto layout = gemmLayoutOf(problem);
    if(!config.has_value() || !layout.has_value())
    {
        if(why != nullptr)
        {
            *why = !config.has_value() ? "not a conv_gemm knob vector"
                                       : "x and y are not both packed channels-last or both "
                                         "packed channels-first";
        }
        return {};
    }
    if(config->math != "bf16x3")
    {
        return gemmPlanOn(problem, context, *config, *layout, why);
    }
    // bf16x3: one form a target. In registers, the kernel reads the graph's tensors as they are.
    const bool inRegisters = gemmSplitsInRegisters(
        hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName));
    if((config->operands == "f32") != inRegisters)
    {
        if(why != nullptr)
        {
            *why = inRegisters
                       ? "bf16x3 splits its operands in registers on this target (operands f32)"
                       : "bf16x3 splits its operands in the conv_tf32_split pass on this target "
                         "(operands bf16)";
        }
        return {};
    }
    if(inRegisters)
    {
        return gemmPlanOn(problem, context, *config, *layout, why);
    }
    auto plan = gemmPlanOn(tripledReduction(problem, *layout), context, *config, *layout, why);
    if(!plan.launches.empty())
    {
        splitOperands(plan, problem, *layout);
    }
    return plan;
}

double gemmScore(const ConvProblem& problem,
                 const MatchContext& context,
                 const KernelDefinition& kernel)
{
    const auto config = gemmConfigOf(kernel);
    const auto layout = gemmLayoutOf(problem);
    if(!config.has_value() || !layout.has_value())
    {
        return 0.0;
    }
    const auto shape = gemmShapeOf(problem, *layout);
    const int64_t rowTiles = divUp(shape.rows, config->bm);
    const int64_t colTiles = divUp(shape.cols, config->bn);
    const int64_t tiles = rowTiles * colTiles;
    const int64_t units
        = std::max<int64_t>(device_units::dispatchUnits(context.deviceProperties), 1);
    // The share of the computed tile area that is the problem's, and how much of one round of
    // the device's units the tiles fill.
    const double used = static_cast<double>(shape.rows) * static_cast<double>(shape.cols)
                        / (static_cast<double>(rowTiles * config->bm)
                           * static_cast<double>(colTiles * config->bn));
    const double fill = std::min(1.0, static_cast<double>(tiles) / static_cast<double>(units));
    const double area = static_cast<double>(config->bm * config->bn) / (256.0 * 256.0);
    const double base = config->atom == "fma" ? 1.0 : 2.0;
    return base + 0.5 * used * fill + 0.01 * area - (config->split != 0 ? 0.001 : 0.0);
}

namespace
{

struct GemmCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return gemmAdmits(problem);
    }

    static double score(const ConvProblem& problem,
                        const MatchContext& context,
                        const KernelDefinition& kernel)
    {
        return gemmScore(problem, context, kernel);
    }

    /// The UKD's tile with the problem's layout and vector widths, split by the planner (split
    /// UKDs), then the fixed-order reduce.
    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        auto result = gemmPlan(problem, context, kernel, &why);
        if(result.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_gemm declined " << kernel.name << ": " << why);
        }
        return result;
    }
};

struct GemmFwd : GemmCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 accumulators at the kernel's hook "y" on
    /// (n, k, z, p, q), i64; split plans apply it on the reduce.
    static constexpr bool FUSION = true;
};

struct GemmBwd : GemmCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

/// The TF32-class siblings (bf16x3: _tf32; xf32: _xf32, gfx942): f32 graphs only, the exact
/// engines' gates, score and planner (gemmPlan adds bf16x3's split).
struct GemmTf32Common : GemmCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        if(problem.dataType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        {
            return "the TF32-class engines serve f32 graphs only";
        }
        return GemmCommon::admits(problem, context);
    }
};

struct GemmFwdTf32 : GemmTf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_fwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_fwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    static constexpr bool FUSION = true;
};

struct GemmBwdTf32 : GemmTf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_bwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_bwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

/// xf32 (gfx942): opt-in (JitkcConvXf32.hpp); bf16x3 is the default TF32-class sibling there too.
struct GemmXf32Common : GemmTf32Common
{
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        const auto optIn = xf32OptInRefusal();
        return optIn.empty() ? GemmTf32Common::admits(problem, context) : optIn;
    }
};

struct GemmFwdXf32 : GemmXf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_fwd_xf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_fwd_xf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    static constexpr bool FUSION = true;
};

struct GemmBwdXf32 : GemmXf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_gemm_bwd_xf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_gemm_bwd_xf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfGemm()
{
    return {engineEntry<GemmFwd>(),
            engineEntry<GemmBwd>(),
            engineEntry<GemmFwdTf32>(),
            engineEntry<GemmBwdTf32>(),
            engineEntry<GemmFwdXf32>(),
            engineEntry<GemmBwdXf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
