// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwise.hpp"

/**
 * @file JitkcConvDepthwiseValuWrw.cpp
 * @brief jitkc:conv_depthwise_valu_wrw: depthwise convolution backward weights on vector ALU
 *        (src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_valu_wrw, module dw.wrw) and, on CDNA, the Hankel
 *        construction on 4x4x4 MFMA (variant hankel, module dw.hankel), compiled at plan build.
 *        Port of the hip kernel provider's CONV_DEPTHWISE_VALU_WRW.
 *
 * The plan cuts the reduction rows (N x output depth x output rows) into partitions sized from
 * the device's dispatch units and the UKD's `bpc` and `fill` (a hankel block is 64 nwg
 * channels): the UKD's partial kernel sums each partition per output channel and tap into an
 * fp32 workspace region, and the fold (conv_depthwise_valu_wrw_fold, the engine's auxiliary
 * kernel) adds the partitions in order and rounds once into dw. One partition: the partial
 * kernel writes dw itself, no workspace and no fold. Every run gives the same bits (no atomics).
 * Depth multiplier 1 or 2 (K = C or 2C; hankel 1).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr std::string_view FOLD = "conv_depthwise_valu_wrw_fold";
/// Threads per block of both kernels; channels per block of the channels-last floor and tile.
constexpr int64_t BLOCK = 256;
constexpr int64_t CHANNELS_PER_BLOCK = 64;
/// Blocks per dispatch unit the partitions aim for at `bpc` 0.
constexpr int64_t BLOCKS_PER_UNIT = 4;
constexpr int64_t MULTIPLIER_MAX = 2;
/// The widest vector the kernels read: alignments above it say nothing more.
constexpr int64_t ALIGNMENT_MAX = 16;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

/// The largest power of two up to ALIGNMENT_MAX dividing the byte alignment the graph declares
/// for tensor @p uid (1 when it declares none).
int64_t declaredAlignment(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto found = tensors.find(uid);
    if(found == tensors.end() || found->second == nullptr || found->second->alignment() <= 0)
    {
        return 1;
    }
    const int64_t declared = found->second->alignment();
    int64_t align = ALIGNMENT_MAX;
    while(align > 1 && declared % align != 0)
    {
        align /= 2;
    }
    return align;
}

/// The vtile knob code `v<cv>s<strip>`: cv channels a thread (0 for "none").
int64_t vectorChannels(const std::string& code)
{
    const auto s = code.find('s');
    if(code.size() < 4 || code.front() != 'v' || s == std::string::npos)
    {
        return 0;
    }
    return std::stoll(code.substr(1, s - 1));
}

/// The hankel knob code `q<Q>g<G>w<NWG>`: NWG 16-channel groups a wave (0 for "none").
int64_t hankelGroups(const std::string& code)
{
    const auto w = code.find('w');
    if(code.size() < 4 || code.front() != 'q' || w == std::string::npos || w + 1 >= code.size())
    {
        return 0;
    }
    return std::stoll(code.substr(w + 1));
}

/// vtile: the channel lanes of a block (channel vectors rounded up to a power of two, at most 64).
int64_t vectorLanes(int64_t channels, int64_t cv)
{
    const int64_t need = divUp(channels, std::max<int64_t>(cv, 1));
    int64_t lanes = 1;
    while(lanes < need && lanes < CHANNELS_PER_BLOCK)
    {
        lanes *= 2;
    }
    return lanes;
}

struct Partitioning
{
    int64_t partitions = 1;
    int64_t rowsPerPartition = 1;
};

/// The HIP original's planner: enough partitions that the partial kernel fills the device (bpc
/// blocks a unit, 4 at bpc 0), each at least one row (a vector tile's row lanes at least four
/// rows each); fill 1 trades partitions for whole rounds of blocks over the units, choosing the
/// fewest rounds x rows a partition among most / 2 .. most partitions.
Partitioning partitionsFor(const ConvProblem& problem,
                           int64_t units,
                           const std::string& variant,
                           int64_t cv,
                           int64_t nwg,
                           int64_t bpc,
                           int64_t fill)
{
    const int64_t rows = problem.n * problem.out.at(0) * problem.out.at(1);
    const bool vtile = variant == "vtile";
    // Blocks a partition: channel vectors (vtile), 64-channel blocks (channels-last), channels.
    int64_t blocksPerPartition = problem.k;
    if(vtile)
    {
        blocksPerPartition = divUp(problem.c, vectorLanes(problem.c, cv) * cv);
    }
    else if(variant == "hankel")
    {
        // dw.hankel: 4 waves x nwg groups of 16 channels a block.
        blocksPerPartition = divUp(problem.c, 64 * std::max<int64_t>(nwg, 1));
    }
    else if(depthwiseLayoutOf(problem) == DepthwiseLayout::CHANNELS_LAST)
    {
        blocksPerPartition = divUp(problem.k, CHANNELS_PER_BLOCK);
    }
    const int64_t wanted = std::max<int64_t>(1, units) * (bpc > 0 ? bpc : BLOCKS_PER_UNIT);
    const int64_t rowsAtLeast = vtile ? 4 * (BLOCK / vectorLanes(problem.c, cv)) : 1;
    const int64_t most = std::clamp<int64_t>(
        divUp(wanted, blocksPerPartition), 1, std::max<int64_t>(1, rows / rowsAtLeast));
    const auto partitionsOf = [rows](int64_t p) { return divUp(rows, divUp(rows, p)); };
    int64_t partitions = partitionsOf(most);
    int64_t bestCost = std::numeric_limits<int64_t>::max();
    const int64_t least = fill != 0 ? std::max({int64_t{1}, most / 2, most - 64}) : most;
    for(int64_t p = most; p >= least; --p)
    {
        const int64_t actual = partitionsOf(p);
        const int64_t cost
            = divUp(actual * blocksPerPartition, std::max<int64_t>(1, units)) * divUp(rows, actual);
        if(cost < bestCost)
        {
            partitions = actual;
            bestCost = cost;
        }
    }
    Partitioning out;
    out.rowsPerPartition = divUp(rows, partitions);
    out.partitions = divUp(rows, out.rowsPerPartition);
    return out;
}

struct DepthwiseValuWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_valu_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_valu_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    /// Depthwise with K = C or 2C, packed; the partitions are sized from the device's units, so
    /// a device that reports none is declined.
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        if(device_units::dispatchUnits(context.deviceProperties) < 1)
        {
            return "the device reports no dispatch units";
        }
        return depthwiseRefusal(problem, MULTIPLIER_MAX);
    }

    /// The floors first (they serve every problem), every other variant after them.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        return kernel.getStringMetadata("variant") == "floor" ? 2.0 : 1.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        const std::string variant = kernel.getStringMetadata("variant");
        const Partitioning split = partitionsFor(
            problem,
            device_units::dispatchUnits(context.deviceProperties),
            variant,
            vectorChannels(kernel.getStringMetadata("vtile")),
            variant == "hankel" ? hankelGroups(kernel.getStringMetadata("hankel")) : 0,
            kernel.getIntMetadata("bpc"),
            kernel.getIntMetadata("fill"));
        const bool direct = split.partitions == 1;
        const int64_t taps = problem.filter.at(0) * problem.filter.at(1) * problem.filter.at(2);
        ConvPlan plan;
        // One fp32 sum a (partition, output channel, tap). One partition: the partial kernel
        // writes dw itself, so there is no workspace and its `partial` param (never read) points
        // at dw.
        if(!direct)
        {
            plan.workspace
                = {{"partial",
                    split.partitions * problem.k * taps * static_cast<int64_t>(sizeof(float))}};
        }
        ConvLaunch partial;
        partial.label = "partial";
        partial.pointers = {{"x", ConvOperand::X, {}},
                            {"w", ConvOperand::W, {}},
                            {"y", ConvOperand::Y, {}},
                            direct ? PointerBinding{"partial", ConvOperand::W, {}}
                                   : PointerBinding{"partial", {}, "partial"}};
        partial.ints = {{"partitions", split.partitions},
                        {"rows_per_partition", split.rowsPerPartition},
                        {"direct", direct ? 1 : 0},
                        {"x_align", declaredAlignment(context, problem.operands.x)},
                        {"y_align", declaredAlignment(context, problem.operands.y)}};
        plan.launches = {partial};
        if(!direct)
        {
            ConvLaunch fold;
            fold.label = "fold";
            fold.auxiliary = std::string(FOLD);
            fold.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))}};
            fold.pointers = {{"w", ConvOperand::W, {}}, {"partial", {}, "partial"}};
            fold.ints = {{"partitions", split.partitions}};
            plan.launches.push_back(fold);
        }
        return plan;
    }
};

} // namespace

std::vector<EngineEntry> enginesOfDepthwiseValuWrw()
{
    return {engineEntry<DepthwiseValuWrw>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
