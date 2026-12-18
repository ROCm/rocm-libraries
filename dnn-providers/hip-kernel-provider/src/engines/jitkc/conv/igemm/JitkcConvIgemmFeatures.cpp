// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"
#include "engines/jitkc/conv/common/JitkcConvXf32.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemm.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemmPlan.hpp"

/**
 * @file JitkcConvIgemmFeatures.cpp
 * @brief What the implicit-GEMM engines (jitkc:conv_igemm_*) run around their kernel: the launch
 *        plan (JitkcConvIgemmPlan.hpp) of the original's staging and split-K, on the shared
 *        conv_common kernels (conv_transpose, conv_copy_strided, conv_split_reduce); and the
 *        TF32-class siblings, one reduced-precision form an engine: jitkc:conv_igemm_{fwd,bwd}_tf32
 *        (bf16x3, every GPU) and jitkc:conv_igemm_{fwd,bwd}_xf32 (xf32, gfx942, opt-in:
 *        HIP_KERNEL_PROVIDER_JITKC_CONV_XF32); their descriptors declare tensor_core, as cuDNN states
 *        its TF32 plans, so a caller excludes them by numerical note.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr int64_t MAX_GRID_YZ = 65535;
/// Work items one dispatch addresses along an axis (the dispatch packet's 32-bit grid size).
constexpr int64_t MAX_DISPATCH_ITEMS = 0xffffffff;
constexpr int64_t MAX_SPLITS = 16;
constexpr int64_t MAX_PARTIAL_BYTES = int64_t{1} << 30;
constexpr int64_t PARTIAL_BYTES = 4;
constexpr int TRANSPOSE_TILE = 64;
constexpr int COPY_UNROLL = 2;
constexpr int REDUCE_DEPTH = 4;
/// The split reduce's association: splits added one after the other from +0, the original's
/// ConvIgemmReduce order (k1ReduceSplits), so the sums are bitwise the original's.
constexpr int64_t REDUCE_GROUPS = 1;
constexpr size_t COPY_RANK = 6;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t elementBytesOf(const std::string& dtype)
{
    return dtype == "f32" ? 4 : 2;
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

/// True when @p strides (n, c, d, h, w) are packed in @p order (innermost first) for @p extents;
/// extent-1 axes may carry any stride.
bool packedInOrder(const Strides& strides,
                   const std::array<int64_t, TENSOR_DIMS>& extents,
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

constexpr std::array<size_t, TENSOR_DIMS> CHANNELS_FIRST{4, 3, 2, 1, 0};

/// An activation of the forward form as the plan stages it: its graph operand, strides and
/// extents (n, c, d, h, w).
struct Activation
{
    ConvOperand operand = ConvOperand::X;
    Strides strides{};
    std::array<int64_t, TENSOR_DIMS> extents{};

    bool channelsLast() const
    {
        return packedChannelsLast(strides, extents);
    }
    bool channelsFirst() const
    {
        return packedInOrder(strides, extents, CHANNELS_FIRST);
    }
    int64_t elements() const
    {
        int64_t count = 1;
        for(const int64_t e : extents)
        {
            count *= e;
        }
        return count;
    }
};

Activation xOf(const ConvProblem& p)
{
    return {ConvOperand::X, p.xStrides, {p.n, p.c, p.in[0], p.in[1], p.in[2]}};
}

Activation yOf(const ConvProblem& p)
{
    return {ConvOperand::Y, p.yStrides, {p.n, p.k, p.out[0], p.out[1], p.out[2]}};
}

/// A staging launch between a graph activation and a packed channels-last workspace region:
/// packed channels-first by the batched transpose ([C][DHW] <-> [DHW][C] per image), any other
/// strides by the strided copy (coalesced on the packed side).
ConvLaunch activationStaging(const std::string& label,
                             const Activation& act,
                             const std::string& region,
                             bool in,
                             const std::string& dtype)
{
    ConvLaunch launch;
    launch.label = label;
    const auto [n, c, d, h, w] = act.extents;
    const int64_t pixels = d * h * w;
    const PointerBinding graph{in ? "src" : "dst", act.operand, {}};
    const PointerBinding staged{in ? "dst" : "src", act.operand, region};
    launch.pointers = {graph, staged};
    if(act.channelsFirst())
    {
        launch.auxiliary = "conv_transpose";
        launch.knobs = {{"dtype", dtype}, {"tile", int64_t{TRANSPOSE_TILE}}};
        launch.ints = {{"batches", n},
                       {"rows", in ? c : pixels},
                       {"cols", in ? pixels : c},
                       {"src_sb", c * pixels},
                       {"src_sr", in ? pixels : c},
                       {"dst_sb", c * pixels},
                       {"dst_sr", in ? c : pixels}};
        return launch;
    }
    launch.auxiliary = "conv_copy_strided";
    launch.knobs = {{"dtype", dtype}, {"unroll", int64_t{COPY_UNROLL}}};
    const auto& s = act.strides;
    const std::array<int64_t, TENSOR_DIMS> packed{pixels * c, h * w * c, w * c, c, 1};
    std::array<int64_t, COPY_RANK> extents{};
    std::array<int64_t, COPY_RANK> src{};
    std::array<int64_t, COPY_RANK> dst{};
    if(in)
    {
        // Destination order (n, d, h, w, c): coalesced on the packed side.
        extents = {1, n, d, h, w, c};
        src = {0, s[0], s[2], s[3], s[4], s[1]};
        dst = {0, packed[0], packed[1], packed[2], packed[3], packed[4]};
    }
    else
    {
        // Destination order (n, c, d, h, w), the graph's order.
        extents = {1, n, c, d, h, w};
        src = {0, packed[0], 1, packed[1], packed[2], packed[3]};
        dst = {0, s[0], s[1], s[2], s[3], s[4]};
    }
    for(size_t i = 0; i < COPY_RANK; ++i)
    {
        const std::string axis = std::to_string(i);
        launch.ints.emplace_back("e" + axis, extents.at(i));
        launch.ints.emplace_back("s" + axis, src.at(i));
        launch.ints.emplace_back("d" + axis, dst.at(i));
    }
    return launch;
}

/// The strided copy of a rank-6 view of the filter into a packed region.
ConvLaunch filterCopy(const std::array<int64_t, COPY_RANK>& extents,
                      const std::array<int64_t, COPY_RANK>& srcStrides,
                      int64_t srcOffsetBytes,
                      const std::string& dtype)
{
    ConvLaunch launch;
    launch.label = "stage_w";
    launch.auxiliary = "conv_copy_strided";
    launch.knobs = {{"dtype", dtype}, {"unroll", int64_t{COPY_UNROLL}}};
    launch.pointers = {PointerBinding{"src", ConvOperand::W, {}, srcOffsetBytes},
                       PointerBinding{"dst", ConvOperand::W, "w_st"}};
    int64_t packed = 1;
    std::array<int64_t, COPY_RANK> dst{};
    for(size_t i = COPY_RANK; i-- > 0;)
    {
        dst.at(i) = packed;
        packed *= extents.at(i);
    }
    for(size_t i = 0; i < COPY_RANK; ++i)
    {
        const std::string axis = std::to_string(i);
        launch.ints.emplace_back("e" + axis, extents.at(i));
        launch.ints.emplace_back("s" + axis, srcStrides.at(i));
        launch.ints.emplace_back("d" + axis, dst.at(i));
    }
    return launch;
}

/// The batched transpose of the filter into a packed region: per batch [rows][cols] -> [cols][rows].
ConvLaunch filterTranspose(int64_t batches, int64_t rows, int64_t cols, const std::string& dtype)
{
    ConvLaunch launch;
    launch.label = "stage_w";
    launch.auxiliary = "conv_transpose";
    launch.knobs = {{"dtype", dtype}, {"tile", int64_t{TRANSPOSE_TILE}}};
    launch.pointers = {PointerBinding{"src", ConvOperand::W, {}},
                       PointerBinding{"dst", ConvOperand::W, "w_st"}};
    launch.ints = {{"batches", batches},
                   {"rows", rows},
                   {"cols", cols},
                   {"src_sb", rows * cols},
                   {"src_sr", cols},
                   {"dst_sb", rows * cols},
                   {"dst_sr", rows}};
    return launch;
}

/// The filter's packed orders, unreflected: K T R S C/g (channels-last) or K C/g T R S.
bool filterPacked(const ConvProblem& p, bool channelsLast)
{
    if(p.flipFilter)
    {
        return false;
    }
    const int64_t cg = p.c / p.groups;
    const int64_t taps = p.filter[0] * p.filter[1] * p.filter[2];
    const int64_t sStride = channelsLast ? cg : 1;
    const auto& s = p.wStrides;
    return (p.k == 1 || s[0] == cg * taps) && (cg == 1 || s[1] == (channelsLast ? 1 : taps))
           && (p.filter[0] == 1 || s[2] == sStride * p.filter[1] * p.filter[2])
           && (p.filter[1] == 1 || s[3] == sStride * p.filter[2])
           && (p.filter[2] == 1 || s[4] == sStride);
}

/// The filter's (t, r, s) strides, negated for convolution mode, and the byte offset of the
/// element the reflected view starts at.
std::array<int64_t, 3> tapStrides(const ConvProblem& p, int64_t elementBytes, int64_t* offsetBytes)
{
    const int64_t sign = p.flipFilter ? -1 : 1;
    int64_t offset = 0;
    std::array<int64_t, 3> strides{};
    for(size_t a = 0; a < 3; ++a)
    {
        strides.at(a) = sign * p.wStrides.at(2 + a);
        if(p.flipFilter)
        {
            offset += (p.filter.at(a) - 1) * p.wStrides.at(2 + a);
        }
    }
    *offsetBytes = offset * elementBytes;
    return strides;
}

/// A patch convolution (withPatchView): one group, every axis's filter equal to its stride, no
/// padding, unit dilation (or a filter of 1) and the input a whole number of patches.
bool isPatchConvolution(const ConvProblem& p)
{
    if(p.groups != 1)
    {
        return false;
    }
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        if(p.filter.at(a) != p.stride.at(a) || p.prePadding.at(a) != 0
           || (p.filter.at(a) != 1 && p.dilation.at(a) != 1)
           || p.out.at(a) * p.filter.at(a) != p.in.at(a))
        {
            return false;
        }
    }
    return p.filter[0] * p.filter[1] * p.filter[2] >= 2;
}

/// The original's residentBlocksOf: an 8-wave block's resident blocks a CU on gfx9 (threads,
/// LDS and accumulators); 0 (the default 2) for smaller blocks and elsewhere.
int64_t residentBlocks(const IgemmConfig& config, int64_t elementBytes, std::string_view arch)
{
    if(device_units::reportsWorkgroupProcessors(arch) || arch == "gfx1250")
    {
        return 0;
    }
    // The flex tile runs one block a CU (the original's residentBlocksFor): the LDS-DMA form's two
    // activation and three filter stages fill a gfx950 CU's LDS (its dma knob is 0, so the formula
    // below would count one stage), the register-staged form's stage and registers a gfx942 one's.
    if(config.flex != 0)
    {
        return 1;
    }
    const int64_t threads = config.threads(64);
    if(threads / 64 < 8)
    {
        return 0;
    }
    const int64_t lds = std::max<int64_t>(1, config.dma) * (config.bm + config.bn)
                        * (config.bk + 16 / elementBytes) * elementBytes;
    const int64_t ldsPerCu = arch == "gfx950" ? 160 * 1024 : 64 * 1024;
    const int64_t registers = divUp(config.bm * config.bn / threads + 64, 8) * 8;
    const int64_t wavesPerSimd = std::clamp<int64_t>(512 / registers, 1, 8);
    const int64_t byWaves = 4 * wavesPerSimd / (threads / 64);
    const int64_t byLds = ldsPerCu / std::max<int64_t>(lds, 1);
    return std::max<int64_t>(1, std::min(byWaves, byLds));
}

} // namespace

int64_t IgemmConfig::threads(int64_t waveSize) const
{
    return atom == "fma" ? 256 : wm * wn * waveSize;
}

std::optional<IgemmConfig> igemmConfigOf(const KernelDefinition& kernel)
{
    IgemmConfig config;
    const auto dtype = stringField(kernel, "dtype");
    const auto atom = stringField(kernel, "atom");
    if(!dtype.has_value() || !atom.has_value())
    {
        return std::nullopt;
    }
    config.dtype = *dtype;
    config.atom = *atom;
    const std::array<std::pair<const char*, int64_t*>, 6> required{{{"bm", &config.bm},
                                                                    {"bn", &config.bn},
                                                                    {"bk", &config.bk},
                                                                    {"wm", &config.wm},
                                                                    {"wn", &config.wn},
                                                                    {"vec", &config.vec}}};
    for(const auto& [name, target] : required)
    {
        const auto value = intField(kernel, name);
        if(!value.has_value() || *value < 0)
        {
            return std::nullopt;
        }
        *target = *value;
    }
    if(config.bm < 1 || config.bn < 1 || config.bk < 1 || config.vec < 1)
    {
        return std::nullopt;
    }
    const std::array<std::pair<const char*, int64_t*>, 11> optional{{{"xcd", &config.xcd},
                                                                     {"halo", &config.halo},
                                                                     {"swz", &config.swz},
                                                                     {"dma", &config.dma},
                                                                     {"pack", &config.pack},
                                                                     {"split", &config.split},
                                                                     {"flex", &config.flex},
                                                                     {"patch", &config.patch},
                                                                     {"fuse", &config.fuse},
                                                                     {"cf", &config.cf},
                                                                     {"cfx", &config.cfx}}};
    for(const auto& [name, target] : optional)
    {
        *target = intField(kernel, name).value_or(0);
    }
    // The backward-data descriptor's default: the filter read in place.
    config.wdirect = intField(kernel, "wdirect").value_or(1);
    return config;
}

int64_t igemmSplitsFor(const ConvProblem& problem,
                       const IgemmConfig& config,
                       const DeviceProperties& device)
{
    return igemmSplitPlanFor(problem, config, device, false).splits;
}

IgemmSplitPlan igemmSplitPlanFor(const ConvProblem& problem,
                                 const IgemmConfig& config,
                                 const DeviceProperties& device,
                                 bool tailAlone)
{
    IgemmSplitPlan plan;
    const int64_t units = device_units::dispatchUnits(device);
    if(units < 1)
    {
        return plan;
    }
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName);
    const bool wgps = device_units::reportsWorkgroupProcessors(arch);
    const bool gfx1250 = arch == "gfx1250";
    const int64_t elementBytes = elementBytesOf(config.dtype);
    int64_t blocksPerUnit = 2;
    if(wgps || gfx1250)
    {
        blocksPerUnit = 1;
    }
    else if(const int64_t resident = residentBlocks(config, elementBytes, arch); resident > 0)
    {
        blocksPerUnit = std::min<int64_t>(resident, 2);
    }
    int64_t minIterations = wgps ? 64 : 2;
    if(gfx1250)
    {
        minIterations = 8;
    }
    const bool forward = problem.direction == ConvDirection::FORWARD;
    int64_t rows = problem.n;
    int64_t phases = 1;
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        rows *= forward ? problem.out.at(a) : divUp(problem.in.at(a), problem.stride.at(a));
        phases *= forward ? 1 : problem.stride.at(a);
    }
    const int64_t columns = (forward ? problem.k : problem.c) / problem.groups;
    const int64_t gridZ = problem.groups * phases;
    const int64_t tiles = divUp(rows, config.bm) * divUp(columns, config.bn) * gridZ;
    const int64_t wanted = units * blocksPerUnit;
    if(tiles >= wanted && config.flex == 0)
    {
        return plan;
    }
    const int64_t reduction = (forward ? problem.c : problem.k) / problem.groups;
    const int64_t taps = problem.filter[0] * problem.filter[1] * problem.filter[2];
    const int64_t phaseTaps = std::max<int64_t>(1, divUp(taps, phases));
    int64_t iterations = phaseTaps * divUp(reduction, config.bk);
    if(config.pack == 1 && reduction < config.bk)
    {
        iterations = divUp(phaseTaps, config.bk / reduction);
    }
    else if(config.pack == 2)
    {
        iterations = divUp(phaseTaps * reduction, config.bk);
    }
    const int64_t outElems = problem.n * columns * problem.groups
                             * (forward ? problem.out[0] * problem.out[1] * problem.out[2]
                                        : problem.in[0] * problem.in[1] * problem.in[2]);
    int64_t splits = std::min({divUp(wanted, tiles), iterations / minIterations, MAX_SPLITS});
    if(config.flex != 0)
    {
        // The flex tile (one block a CU): the original's flexTailSplit over the whole grid (its
        // tail-only launch is not ported): the fewest k-steps along the rounds of the device's
        // units, a split block paying a fixed cost (flexSplitCost: 20 k-steps for the LDS-DMA
        // form, 14 for the register-staged one). The register-staged 256-wide forward runs
        // unsplit on grids under the units (its splits measured slower there).
        if(config.atom == "mfma16" && config.bn == 256 && forward && tiles < units)
        {
            return plan;
        }
        // The tail split (tailAlone): the row tiles that fill whole rounds of the units run
        // unsplit in one launch, the rest split in a second, when that costs fewer k-steps.
        const int64_t flexSplitCost = config.atom == "mfma16x32" ? 20 : 14;
        const int64_t rowTiles = divUp(rows, config.bm);
        const int64_t rowWidth = tiles / rowTiles;
        int64_t bestCost = divUp(tiles, wanted) * iterations;
        splits = 1;
        int64_t splitRowTile = 0;
        const auto consider = [&](int64_t first) {
            const int64_t tail = (rowTiles - first) * rowWidth;
            for(int64_t s = 2; s <= MAX_SPLITS; ++s)
            {
                const int64_t cost
                    = divUp(first * rowWidth, wanted) * iterations
                      + divUp(tail * s, wanted) * (divUp(iterations, s) + flexSplitCost);
                if(cost < bestCost)
                {
                    bestCost = cost;
                    splits = s;
                    splitRowTile = first;
                }
            }
        };
        const int64_t full = tiles / wanted * wanted / rowWidth;
        if(tailAlone && full > 0 && full < rowTiles)
        {
            consider(full);
        }
        consider(0);
        plan.splitRowTile = splitRowTile;
    }
    while(
        splits > 1
        && (splits * outElems * PARTIAL_BYTES > MAX_PARTIAL_BYTES || gridZ * splits > MAX_GRID_YZ))
    {
        --splits;
    }
    plan.splits = std::max<int64_t>(splits, 1);
    if(plan.splits < 2)
    {
        plan.splitRowTile = 0;
    }
    return plan;
}

ConvPlan igemmPlan(const ConvProblem& problem,
                   const MatchContext& context,
                   const KernelDefinition& kernel,
                   std::string* why)
{
    const auto decline = [why](const char* reason) {
        if(why != nullptr)
        {
            *why = reason;
        }
        return ConvPlan{};
    };
    const auto config = igemmConfigOf(kernel);
    if(!config.has_value())
    {
        return decline("not a conv_igemm knob vector");
    }
    const bool forward = problem.direction == ConvDirection::FORWARD;
    const std::string& dtype = config->dtype;
    const int64_t elementBytes = elementBytesOf(dtype);
    const int64_t cg = problem.c / problem.groups;
    const int64_t kg = problem.k / problem.groups;
    const int64_t taps = problem.filter[0] * problem.filter[1] * problem.filter[2];

    // The gathered input and the written output of the GEMM, in the kernel's roles.
    const Activation input = forward ? xOf(problem) : yOf(problem);
    const Activation output = forward ? yOf(problem) : xOf(problem);
    // A cfx config reads a packed channels-first input in place; only such inputs.
    if(config->cfx != 0 && !input.channelsFirst())
    {
        return decline("the channels-first-input config needs a packed channels-first input");
    }
    const bool stageIn = !input.channelsLast() && config->cfx == 0;
    // A cf config writes a packed channels-first output in place; only such outputs.
    if(config->cf != 0 && !output.channelsFirst())
    {
        return decline("the channels-first-output config needs a packed channels-first output");
    }
    const bool stageOut = !output.channelsLast() && config->cf == 0;

    // Col2im (patch 3): backward data as the GEMM over dy's positions with T R S C columns,
    // which conv_igemm_col2im sums into dx. A patch convolution takes the patch view instead.
    const bool col2im = !forward && config->patch == 3;
    if(col2im && isPatchConvolution(problem))
    {
        return decline("col2im: a patch convolution (the patch view writes it with no columns)");
    }

    // The filter the config reads: forward K T R S C/g, backward data the [g][tap][c][k] copy
    // (wdirect 0) or K T R S C/g in place (wdirect 1; col2im's columns are its rows, staged to
    // K T R S C when the graph's filter is not that).
    const bool krsc = filterPacked(problem, true);
    std::optional<ConvLaunch> stageW;
    // Group fusion (fuse F): F groups as one block-diagonal group; conv_igemm_expand writes its
    // filter (any layout, convolution mode reflected) and the convolution runs G / F groups.
    const int64_t fuse = config->fuse;
    if(fuse > 0 && problem.groups % fuse != 0)
    {
        return decline("group fusion: the groups are not a multiple of the fused count");
    }
    if(fuse > 0)
    {
        // Its filter is the expanded copy, below.
    }
    else if((forward || col2im) && !krsc)
    {
        if(filterPacked(problem, false))
        {
            // Per output channel [C/g][taps] -> [taps][C/g].
            stageW = filterTranspose(problem.k, cg, taps, dtype);
        }
        else
        {
            int64_t offset = 0;
            const auto t = tapStrides(problem, elementBytes, &offset);
            stageW = filterCopy(
                {1, problem.k, problem.filter[0], problem.filter[1], problem.filter[2], cg},
                {0, problem.wStrides[0], t[0], t[1], t[2], problem.wStrides[1]},
                offset,
                dtype);
        }
    }
    else if(!forward && config->wdirect == 0)
    {
        if(krsc)
        {
            // Per group [K/g][taps C/g] -> [taps C/g][K/g].
            stageW = filterTranspose(problem.groups, kg, taps * cg, dtype);
        }
        else
        {
            int64_t offset = 0;
            const auto t = tapStrides(problem, elementBytes, &offset);
            stageW = filterCopy(
                {problem.groups, problem.filter[0], problem.filter[1], problem.filter[2], cg, kg},
                {kg * problem.wStrides[0],
                 t[0],
                 t[1],
                 t[2],
                 problem.wStrides[1],
                 problem.wStrides[0]},
                offset,
                dtype);
        }
    }
    else if(!forward && !krsc && fuse == 0)
    {
        return decline(
            "the direct-filter config needs a packed K T R S C/g cross-correlation filter");
    }

    // Split-K: a split config runs only where the analytic plan splits (its no-split twin is the
    // split 0 config).
    int64_t splits = 1;
    int64_t first = 0; // the flex tail split: row tiles run unsplit before the split launch
    const int64_t outChans = output.extents[1];
    const int64_t outRows = output.elements() / outChans;
    if(config->split != 0)
    {
        // The tail split needs a plain channels-last output (the reduce covers the tail rows as
        // one run) and no fused epilogue (the original's all-or-none rule).
        const bool tailAlone = config->flex != 0 && problem.epilogue.empty() && !stageOut
                               && outRows < (int64_t{1} << 31);
        const auto sp = igemmSplitPlanFor(problem, *config, context.deviceProperties, tailAlone);
        splits = sp.splits;
        first = sp.splitRowTile;
        if(splits < 2)
        {
            return decline("the split-K plan does not split this problem");
        }
    }
    const int64_t rowTiles = divUp(outRows, config->bm);
    const int64_t tailRows = outRows - first * config->bm;

    // One dispatch addresses at most 2^32 - 1 work items along x (the dispatch packet's 32-bit
    // grid size; hipModuleLaunchKernel refuses more), and the grid's x is the GEMM's row tiles.
    // A larger grid runs as batch slices: launches over whole images, each with its own N and
    // its tensors' pointers at the slice's first image (the kernel's rows start at an image).
    // The block size is counted at 64-lane waves, an upper bound on every target.
    int64_t imageRows = 1;
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        imageRows *= forward || col2im ? problem.out.at(a)
                                       : divUp(problem.in.at(a), problem.stride.at(a));
    }
    const int64_t sliceTiles = MAX_DISPATCH_ITEMS / config->threads(64);
    int64_t sliceImages = problem.n;
    if(divUp(problem.n * imageRows, config->bm) > sliceTiles)
    {
        if(splits > 1 || col2im)
        {
            return decline("a grid past one dispatch's 2^32 - 1 work items with split-K or "
                           "col2im (their workspace is indexed by the whole batch)");
        }
        sliceImages = sliceTiles * config->bm / imageRows;
        if(sliceImages < 1)
        {
            return decline("one image's row tiles past one dispatch's 2^32 - 1 work items");
        }
    }

    ConvPlan plan;
    if(stageIn)
    {
        plan.workspace.push_back({"in_cl", input.elements() * elementBytes});
    }
    if(stageW.has_value())
    {
        plan.workspace.push_back({"w_st", problem.k * taps * cg * elementBytes});
    }
    if(fuse > 0)
    {
        plan.workspace.push_back({"w_fused", problem.k * taps * fuse * cg * elementBytes});
    }
    const int64_t dyPositions = problem.n * problem.out[0] * problem.out[1] * problem.out[2];
    if(col2im)
    {
        plan.workspace.push_back({"columns", dyPositions * problem.c * taps * PARTIAL_BYTES});
    }
    else if(splits > 1)
    {
        plan.workspace.push_back({"partials", splits * tailRows * outChans * PARTIAL_BYTES});
    }
    else if(stageOut)
    {
        plan.workspace.push_back({"out_cl", output.elements() * elementBytes});
    }

    if(stageIn)
    {
        plan.launches.push_back(activationStaging("stage_in", input, "in_cl", true, dtype));
    }
    if(stageW.has_value())
    {
        plan.launches.push_back(*stageW);
    }
    if(fuse > 0)
    {
        ConvLaunch expand;
        expand.label = "expand_w";
        expand.auxiliary = "conv_igemm_expand";
        expand.knobs = {{"dtype", dtype}};
        expand.pointers = {PointerBinding{"w", ConvOperand::W, {}},
                           PointerBinding{"wx", ConvOperand::W, "w_fused"}};
        expand.ints = {{"fuse", fuse}};
        plan.launches.push_back(expand);
    }
    ConvLaunch main;
    main.label = "main";
    main.ints = {{"xcds", device_units::xcdCount(context.deviceProperties)}};
    if(fuse > 0)
    {
        main.ints.emplace_back("G", problem.groups / fuse);
    }
    const std::string inParam = forward ? "x" : "y";
    const std::string outParam = forward ? "y" : "x";
    std::string outRegion;
    if(col2im)
    {
        outRegion = "columns";
    }
    else if(splits > 1)
    {
        outRegion = "partials";
        main.ints.emplace_back("splits", splits);
    }
    else if(stageOut)
    {
        outRegion = "out_cl";
    }
    std::string wRegion;
    if(fuse > 0)
    {
        wRegion = "w_fused";
    }
    else if(stageW.has_value())
    {
        wRegion = "w_st";
    }
    main.pointers = {PointerBinding{inParam, input.operand, stageIn ? "in_cl" : ""},
                     PointerBinding{"w", ConvOperand::W, wRegion},
                     PointerBinding{outParam, output.operand, outRegion}};
    if(first > 0)
    {
        // The tail split's head: the row tiles before the split ones, unsplit (the config's split 0
        // form), straight into the output; the split launch's grid covers the rest, and the kernel
        // takes its first row tile from its grid.
        ConvLaunch head = main;
        head.label = "head";
        head.knobs = {{"split", int64_t{0}}};
        head.ints = {{"xcds", device_units::xcdCount(context.deviceProperties)}};
        head.pointers.back().region.clear();
        plan.launchGrids.push_back({plan.launches.size(), {first, std::nullopt, std::nullopt}});
        plan.launches.push_back(head);
        plan.launchGrids.push_back(
            {plan.launches.size(), {rowTiles - first, std::nullopt, std::nullopt}});
    }
    if(sliceImages >= problem.n)
    {
        plan.launches.push_back(main);
    }
    else
    {
        // Batch slices (above): the gathered input and the output at the slice's first image,
        // in the graph's tensors or the staged channels-last copies; each slice applies the
        // fused epilogue to its own images.
        const auto imageBytes = [elementBytes](const Activation& act, bool staged) {
            const int64_t perImage = staged ? act.elements() / act.extents[0] : act.strides[0];
            return perImage * elementBytes;
        };
        const int64_t inImage = imageBytes(input, stageIn);
        const int64_t outImage = imageBytes(output, stageOut);
        for(int64_t n0 = 0; n0 < problem.n; n0 += sliceImages)
        {
            ConvLaunch slice = main;
            slice.label = "main@" + std::to_string(n0);
            slice.ints.emplace_back("N", std::min(sliceImages, problem.n - n0));
            slice.pointers.front().offsetBytes = n0 * inImage;
            slice.pointers.back().offsetBytes = n0 * outImage;
            plan.epilogueLaunches.emplace_back(plan.launches.size(), n0);
            plan.launches.push_back(slice);
        }
    }
    if(col2im)
    {
        // Each dx element sums its existing taps' columns (any dx strides: no copy-out).
        ConvLaunch sum;
        sum.label = "col2im";
        sum.auxiliary = "conv_igemm_col2im";
        sum.knobs = {{"dtype", dtype}};
        sum.pointers = {PointerBinding{"cols", ConvOperand::X, "columns"},
                        PointerBinding{"x", ConvOperand::X, {}}};
        plan.launches.push_back(sum);
        return plan;
    }
    if(splits > 1)
    {
        // The fixed-order reduce, straight into the output's own strides, applying the fused
        // epilogue (the last launch). Splits add in split order (REDUCE_GROUPS), as the
        // original's.
        ConvLaunch reduce;
        reduce.label = "reduce";
        reduce.auxiliary = "conv_split_reduce";
        reduce.knobs = {{"otype", dtype},
                        {"groups", REDUCE_GROUPS},
                        {"blend", false},
                        {"depth", int64_t{REDUCE_DEPTH}}};
        reduce.pointers = {PointerBinding{"partial", output.operand, "partials"},
                           PointerBinding{"y", output.operand, {}}};
        const auto [n, c, d, h, w] = output.extents;
        const auto& s = output.strides;
        if(first > 0)
        {
            // The tail rows of the channels-last output as one run from row first x bm.
            reduce.pointers.back().offsetBytes = first * config->bm * outChans * elementBytes;
            reduce.ints = {{"e0", 1},
                           {"e1", 1},
                           {"e2", 1},
                           {"e3", 1},
                           {"e4", tailRows},
                           {"e5", outChans},
                           {"slab", tailRows * outChans},
                           {"splits", splits},
                           {"y_s0", 0},
                           {"y_s1", 0},
                           {"y_s2", 0},
                           {"y_s3", 0},
                           {"y_s4", outChans},
                           {"y_s5", 1}};
        }
        else
        {
            reduce.ints = {{"e0", 1},
                           {"e1", n},
                           {"e2", d},
                           {"e3", h},
                           {"e4", w},
                           {"e5", c},
                           {"slab", output.elements()},
                           {"splits", splits},
                           {"y_s0", 0},
                           {"y_s1", s[0]},
                           {"y_s2", s[2]},
                           {"y_s3", s[3]},
                           {"y_s4", s[4]},
                           {"y_s5", s[1]}};
        }
        // A packed channels-last output without a fused epilogue (the flex tail's rows, or all of
        // them) is one run indexed like the partials: the shared rule walks it in rows of the
        // reduce's full lane width rather than rows of the output channels, whose power-of-two
        // lane rows leave lanes idle (384 channels: a quarter). A fused epilogue or a strided
        // output keeps channel rows.
        splitReduceFullLaneRows(reduce, !problem.epilogue.empty());
        reduce.floats = {{"alpha", 1.0}, {"beta", 0.0}};
        plan.launches.push_back(reduce);
        // The reduce applies a fused epilogue at its own hook: i1 (n), i5 (k), i2..i4 (z, p, q).
        plan.epilogueLaunches.emplace_back(
            plan.launches.size() - 1, 0, EpilogueHook{"y", {"i1", "i5", "i2", "i3", "i4"}, "i64"});
    }
    else if(stageOut)
    {
        // The convolution applies the fused epilogue (each batch slice its own, above); the
        // copy-out moves the final values.
        if(plan.epilogueLaunches.empty())
        {
            plan.epilogueLaunches.emplace_back(plan.launches.size() - 1);
        }
        plan.launches.push_back(activationStaging("stage_out", output, "out_cl", false, dtype));
    }
    return plan;
}

namespace
{

/// The TF32-class siblings (bf16x3: _tf32; xf32: _xf32): f32 graphs only, the exact engines'
/// gates, score and plan.
struct IgemmTf32Common
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        if(problem.dataType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        {
            return "the TF32-class engines serve f32 graphs only";
        }
        return igemmAdmits(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        return igemmScore(kernel);
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        auto result = igemmPlan(problem, context, kernel, &why);
        if(result.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_igemm TF32-class declined " << kernel.name << ": "
                                                                           << why);
        }
        return result;
    }
};

struct IgemmFwdTf32 : IgemmTf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_fwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_fwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    static constexpr bool FUSION = true;
};

struct IgemmBwdTf32 : IgemmTf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_bwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_bwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

/// xf32 (gfx942): opt-in (JitkcConvXf32.hpp); bf16x3 is the default TF32-class sibling there too.
struct IgemmXf32Common : IgemmTf32Common
{
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        const auto optIn = xf32OptInRefusal();
        return optIn.empty() ? IgemmTf32Common::admits(problem, context) : optIn;
    }
};

struct IgemmFwdXf32 : IgemmXf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_fwd_xf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_fwd_xf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    static constexpr bool FUSION = true;
};

struct IgemmBwdXf32 : IgemmXf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_bwd_xf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_bwd_xf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfIgemmFeatures()
{
    return {engineEntry<IgemmFwdTf32>(),
            engineEntry<IgemmBwdTf32>(),
            engineEntry<IgemmFwdXf32>(),
            engineEntry<IgemmBwdXf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
