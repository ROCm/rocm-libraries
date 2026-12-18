// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/direct/JitkcConvDirect.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"

/**
 * @file JitkcConvDirect.cpp
 * @brief jitkc:conv_direct_{fwd,bwd} and their three-bf16 siblings jitkc:conv_direct_{fwd,bwd}_tf32: the
 *        stride-1 direct convolution (src/engines/jitkc/conv/direct/kernels/conv_direct), a port of the hip kernel provider's
 *        CONV_DIRECT engines. Each UKD is a shipped config (policy C); the planner below fits it to the problem
 *        and the plan runs, in order: a staging copy of a non-channels-last input, the weight pre-pass, the
 *        three-bf16 input split (TF32), the convolution (its K2_LARGE build past 2 GiB images), and a staging
 *        copy of a non-channels-last output. JIT only, ranked after the provider's other conv engines.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::MetadataValues;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();
constexpr int64_t BUFFER_LIMIT = std::numeric_limits<int32_t>::max();
constexpr int64_t MAX_GRID_YZ = 65535;
constexpr int64_t MAX_SPLITS = 16;
constexpr int64_t UINT_LIMIT = std::numeric_limits<uint32_t>::max();
constexpr int TRANSPOSE_TILE = 64;
constexpr int COPY_UNROLL = 2;
/// The three-bf16 input split's block pattern: [hi | hi' | lo] (conv_tf32_split a_pattern).
constexpr int64_t SPLIT_INPUT_PATTERN = 24;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int elementBytesOf(const std::string& type)
{
    return type == "f32" ? 4 : 2;
}

std::optional<int64_t> intField(const KernelDefinition& kernel, const std::string& name)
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

std::optional<std::string> stringField(const KernelDefinition& kernel, const std::string& name)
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

/// The largest halo (pixels) of a block of @p bm output pixels: k2HaloMax.
int64_t haloMax(int64_t bm, int64_t r, int64_t s)
{
    int64_t best = 0;
    for(int64_t tw = 8; tw <= 16; ++tw)
    {
        const int64_t th = std::max<int64_t>(1, bm / tw);
        best = std::max(best, (th + r - 1) * (tw + s - 1));
    }
    return best;
}

/// k2RunHalo: the pixels a run of @p bm pixels of a strip @p ws columns wide stages.
int64_t runHalo(int64_t bm, int64_t r, int64_t s, int64_t ws)
{
    const int64_t rows = bm % ws == 0 ? bm / ws : (ws - 1 + bm + ws - 1) / ws;
    return (rows + r - 1) * (ws + s - 1);
}

/// True when @p strides (n, c, d, h, w) are packed channels-last (or channels-first) for @p extents;
/// extent-1 axes may carry any stride.
bool packedInOrder(const Strides& strides,
                   const std::array<int64_t, TENSOR_DIMS>& extents,
                   const std::array<size_t, TENSOR_DIMS>& order)
{
    int64_t expected = 1;
    for(const size_t axis : order)
    {
        if(extents[axis] != 1 && strides[axis] != expected)
        {
            return false;
        }
        expected *= extents[axis];
    }
    return true;
}

constexpr std::array<size_t, TENSOR_DIMS> CHANNELS_LAST{1, 4, 3, 2, 0};
constexpr std::array<size_t, TENSOR_DIMS> CHANNELS_FIRST{4, 3, 2, 1, 0};

/// The forward form's input (in) or output activation: its graph operand, strides and extents.
struct Activation
{
    ConvOperand operand = ConvOperand::X;
    Strides strides{};
    std::array<int64_t, TENSOR_DIMS> extents{};

    bool channelsLast() const
    {
        return packedInOrder(strides, extents, CHANNELS_LAST);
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

Activation inputOf(const ConvProblem& problem, const DirectForm& form)
{
    const bool forward = problem.direction == ConvDirection::FORWARD;
    return {forward ? ConvOperand::X : ConvOperand::Y,
            forward ? problem.xStrides : problem.yStrides,
            {form.n, form.c, form.di, form.hi, form.wi}};
}

Activation outputOf(const ConvProblem& problem, const DirectForm& form)
{
    const bool forward = problem.direction == ConvDirection::FORWARD;
    return {forward ? ConvOperand::Y : ConvOperand::X,
            forward ? problem.yStrides : problem.xStrides,
            {form.n, form.k, form.dout, form.ho, form.wo}};
}

/// The bytes of the largest window a config's input loads address from one 64-bit base (the K2_LARGE
/// build): the halo rows of one plane, or the planes a run tile's rows span.
int64_t inputWindowBytes(const DirectForm& a,
                         const DirectConfig& config,
                         const DirectTile& tile,
                         int64_t reduction,
                         int64_t operandBytes)
{
    const int64_t row = a.wi * reduction * operandBytes;
    const int64_t plane = row * a.hi;
    if(config.cf != 0)
    {
        // Channels-first rows: a chunk's bc channels, every input plane of each.
        return static_cast<int64_t>(config.bc) * a.di * a.hi * a.wi * operandBytes;
    }
    if(config.zring())
    {
        // z-ring: one input plane per window.
        return plane;
    }
    if(config.rows())
    {
        if(config.line != 0 || config.un > 1)
        {
            return plane * a.di * config.un;
        }
        return (tile.th + static_cast<int64_t>(config.r - 1) * config.dil) * row;
    }
    if(config.run != 0)
    {
        const int64_t ws = a.wo % tile.tw != 0 ? a.wo % tile.tw : tile.tw;
        const int64_t rows = (2 * ws - 2 + config.bm) / ws;
        return (divUp(rows, tile.th) + 1) * plane;
    }
    return (tile.th + config.r - 1) * row;
}

/// The UKD's knob vector without the fields jitkc hipdnn adds (jitkc_*), with the per-problem build variants
/// set: large (K2_LARGE windows) and edges (z-ring edge tiles).
MetadataValues variantKnobs(const KernelDefinition& kernel, bool large, bool edges)
{
    MetadataValues knobs;
    for(const auto& [name, value] : kernel.metadata)
    {
        if(name.rfind("jitkc_", 0) != 0)
        {
            knobs[name] = value;
        }
    }
    knobs["large"] = int64_t{large ? 1 : 0};
    knobs["edges"] = int64_t{edges ? 1 : 0};
    return knobs;
}

/// A staging launch between a graph activation and a packed channels-last region.
ConvLaunch stagingLaunch(const std::string& label,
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
    const PointerBinding staged{in ? "dst" : "src", ConvOperand::X, region};
    launch.pointers = {graph, staged};
    if(act.channelsFirst())
    {
        // Per image a [C][DHW] <-> [DHW][C] transpose.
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
    const std::array<int64_t, 5> packed{pixels * c, h * w * c, w * c, c, 1};
    std::array<int64_t, 6> extents{};
    std::array<int64_t, 6> src{};
    std::array<int64_t, 6> dst{};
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
    for(size_t i = 0; i < 6; ++i)
    {
        const std::string axis = std::to_string(i);
        launch.ints.emplace_back("e" + axis, extents[i]);
        launch.ints.emplace_back("s" + axis, src[i]);
        launch.ints.emplace_back("d" + axis, dst[i]);
    }
    return launch;
}

} // namespace

int DirectConfig::pixels() const
{
    if(rows())
    {
        return wp * pw * wq * 16;
    }
    return fma() && nt > 0 ? (threads / nt) * tm : bm;
}

int DirectConfig::columns() const
{
    if(rows())
    {
        return wk * fn * 16;
    }
    return fma() ? nt * tn : bn;
}

namespace
{

/// Three-bf16 WMMA tiles with one accumulator set alternate their accumulation sign a chunk on gfx12 (the main kernel
/// and the format pass gate it on the target; DESIGN.md "gfx12 bf16 WMMA accumulation"): the format pass is told the
/// chunk (alt) and negates the weights of every even chunk there.
bool alternatingSign(const DirectConfig& c)
{
    return c.math != 0 && c.atom == "wmma" && (c.ring == 0 || c.kd == 1) && c.bl == 0
           && c.split == 0;
}

} // namespace

int DirectConfig::atomStep() const
{
    if(atom == "mfma16")
    {
        return xt == "f32" ? 4 : 16;
    }
    if(atom == "mfma32")
    {
        return xt == "f32" ? 2 : 8;
    }
    if(atom == "mfma16x32")
    {
        return 32;
    }
    if(atom == "mfma16_908")
    {
        return 8;
    }
    if(atom == "mfma32_908")
    {
        return 4;
    }
    if(atom == "wmma125")
    {
        return xt == "f32" ? 4 : 32;
    }
    if(atom == "fma")
    {
        return 1;
    }
    return 16; // mfma32x16, wmma
}

int DirectConfig::formatGranule() const
{
    // z-ring stages are whole 64-byte channel blocks, which its weights are formatted in (each fragment load
    // reads whole 128-byte lines).
    if(zring())
    {
        return ZRING_BLOCK_BYTES / 2;
    }
    return bl != 0 ? bc : atomStep();
}

std::optional<DirectConfig> directConfigOf(const KernelDefinition& kernel)
{
    DirectConfig config;
    const std::array<std::pair<const char*, std::string*>, 4> strings{{{"kind", &config.kind},
                                                                       {"atom", &config.atom},
                                                                       {"dtype", &config.dtype},
                                                                       {"xt", &config.xt}}};
    for(const auto& [name, target] : strings)
    {
        const auto value = stringField(kernel, name);
        if(!value.has_value())
        {
            return std::nullopt;
        }
        *target = *value;
    }
    const std::array<std::pair<const char*, int*>, 32> ints{
        {{"math", &config.math},   {"kd", &config.kd},           {"r", &config.r},
         {"s", &config.s},         {"bm", &config.bm},           {"bn", &config.bn},
         {"bc", &config.bc},       {"wm", &config.wm},           {"wn", &config.wn},
         {"vec", &config.vec},     {"ring", &config.ring},       {"bl", &config.bl},
         {"split", &config.split}, {"xpf", &config.xpf},         {"run", &config.run},
         {"cf", &config.cf},       {"tm", &config.tm},           {"tn", &config.tn},
         {"nt", &config.nt},       {"threads", &config.threads}, {"pipe", &config.pipe},
         {"pw", &config.pw},       {"fn", &config.fn},           {"wp", &config.wp},
         {"wq", &config.wq},       {"wk", &config.wk},           {"pp", &config.pp},
         {"epi", &config.epi},     {"un", &config.un},           {"line", &config.line},
         {"dil", &config.dil},     {"bpu", &config.bpu}}};
    for(const auto& [name, target] : ints)
    {
        const auto value = intField(kernel, name);
        if(!value.has_value() || *value < 0 || *value > INT_LIMIT)
        {
            return std::nullopt;
        }
        *target = static_cast<int>(*value);
    }
    if((config.kind != "mma" && config.kind != "fma" && config.kind != "rows"
        && config.kind != "zring")
       || config.bc < 1 || config.vec < 1 || config.kd < 1 || config.r < 1 || config.s < 1
       || config.columns() < 1 || config.pixels() < 1 || (config.fma() && config.tm < 1)
       || config.dil < 1 || config.bpu < 1 || (config.rows() && config.un < 1))
    {
        return std::nullopt;
    }
    return config;
}

bool directOneRow(const ConvProblem& problem)
{
    return problem.in[0] == 1 && problem.in[1] == 1 && problem.out[1] == 1 && problem.filter[0] == 1
           && problem.filter[1] == 1;
}

int64_t directDilation(const ConvProblem& problem)
{
    int64_t dilation = 1;
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        // An axis the filter does not span takes any dilation.
        if(problem.filter[axis] > 1 && problem.dilation[axis] != 1)
        {
            if(dilation != 1 && dilation != problem.dilation[axis])
            {
                return 0;
            }
            dilation = problem.dilation[axis];
        }
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.filter[axis] > 1 && problem.dilation[axis] != dilation)
        {
            return 0;
        }
    }
    return dilation;
}

std::string directAdmits(const ConvProblem& problem)
{
    if(problem.direction == ConvDirection::BACKWARD_WEIGHTS)
    {
        return "backward weights is not a direct-kernel direction";
    }
    if(problem.groups != 1)
    {
        return "grouped convolution";
    }
    const bool oneRow = directOneRow(problem);
    if((problem.spatialRank != 2 && problem.spatialRank != 3)
       && (problem.spatialRank != 1 || !oneRow))
    {
        return "a spatial rank the direct kernels do not serve (1-D only as a line tile's one-row "
               "image)";
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.stride[axis] != 1)
        {
            return "a stride other than 1";
        }
    }
    const int64_t dilation = directDilation(problem);
    if(dilation == 0 || (dilation != 1 && problem.spatialRank == 3))
    {
        return "dilations that differ between the filter's axes, or a dilated 3-D filter";
    }
    const bool known = std::any_of(DIRECT_FILTERS.begin(),
                                   DIRECT_FILTERS.end(),
                                   [&](const auto& f) {
                                       return f[0] == problem.filter[0] && f[1] == problem.filter[1]
                                              && f[2] == problem.filter[2];
                                   })
                       || (oneRow
                           && std::any_of(DIRECT_LINE_FILTERS.begin(),
                                          DIRECT_LINE_FILTERS.end(),
                                          [&](int64_t w) { return w == problem.filter[2]; }));
    if(!known)
    {
        return "a filter the direct kernels are not instantiated for";
    }
    return {};
}

DirectForm directFormOf(const ConvProblem& problem)
{
    DirectForm form;
    const bool forward = problem.direction == ConvDirection::FORWARD;
    form.n = problem.n;
    form.c = forward ? problem.c : problem.k;
    form.k = forward ? problem.k : problem.c;
    const auto& in = forward ? problem.in : problem.out;
    const auto& out = forward ? problem.out : problem.in;
    form.di = in[0];
    form.hi = in[1];
    form.wi = in[2];
    form.dout = out[0];
    form.ho = out[1];
    form.wo = out[2];
    // Backward data pads dy by the filter's reach less the forward padding.
    std::array<int64_t, SPATIAL_DIMS> pads{};
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        pads[axis] = forward ? problem.prePadding[axis]
                             : (problem.filter[axis] - 1) * problem.dilation[axis]
                                   - problem.prePadding[axis];
    }
    form.pd = pads[0];
    form.ph = pads[1];
    form.pw = pads[2];
    return form;
}

std::optional<DirectTile> directTileFor(const DirectForm& a,
                                        const DirectConfig& config,
                                        int64_t columnBlocks,
                                        int64_t dispatchUnits)
{
    const int64_t pixels = config.pixels();
    const int64_t run = config.fma() ? config.tm : 1;
    // Channels-first tiles: CF_MIN_TW columns wide where the output is (8 at least), in whole 8-column runs
    // (their channel-major stores are 16-byte runs), within 3/2 of the halo bound (wide, short tiles).
    constexpr int64_t CF_MIN_TW = 32;
    const bool cf = config.cf != 0;
    const int64_t bound = haloMax(pixels, config.r, config.s) * (cf ? 3 : 2) / 2;
    const int64_t step = cf ? 8 : run;
    const int64_t narrowest = cf ? std::min(CF_MIN_TW, std::max<int64_t>(8, a.wo / 8 * 8)) : run;
    DirectTile best;
    double bestCost = -1.0;
    const int64_t widest = std::min(pixels, divUp(a.wo, step) * step);
    for(int64_t tw = narrowest; tw <= widest; tw += step)
    {
        int64_t th = std::min(pixels / tw, a.ho);
        while(th > 0 && (th + config.r - 1) * (tw + config.s - 1) > bound)
        {
            --th;
        }
        if(th < 1)
        {
            continue;
        }
        const double tiles
            = static_cast<double>(divUp(a.ho, th)) * static_cast<double>(divUp(a.wo, tw));
        const double cost
            = tiles
              * (static_cast<double>(pixels)
                 + 0.5 * static_cast<double>((th + config.r - 1) * (tw + config.s - 1)));
        // On a tie, a width of whole 16-pixel runs: a 16-lane fragment then reads one halo row.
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
    best.tilesW = divUp(a.wo, best.tw);
    best.tilesH = divUp(a.ho, best.th);
    // Depth is split until the grid has 4 blocks per unit when streaming (down to KD planes a block), 8
    // otherwise (down to one plane).
    const int64_t minDs = config.ring != 0 ? config.kd : 1;
    const int64_t spatial = best.tilesW * best.tilesH * a.n * columnBlocks;
    const int64_t target = (minDs == 1 ? 8 : 4) * std::max<int64_t>(1, dispatchUnits);
    best.ds = a.dout;
    while(best.ds > minDs && spatial * divUp(a.dout, best.ds) < target)
    {
        best.ds = std::max(minDs, (best.ds + 1) / 2);
    }
    best.tilesD = divUp(a.dout, best.ds);
    best.blocks = spatial * best.tilesD;
    return best;
}

std::optional<DirectTile>
    directRunTileFor(const DirectForm& a, const DirectConfig& config, int64_t columnBlocks)
{
    constexpr int64_t STRIP = 16;
    // A plane's virtual rows: at least the output's, and enough that a filter row reaching past a plane's
    // last row reads the input's zero padding on both readings.
    const int64_t trailH = a.ho + config.r - 1 - a.hi - a.ph;
    const int64_t hv = std::max(a.ho, a.hi + std::max(a.ph, trailH));
    const int64_t raster = a.dout * hv;
    const int64_t ws = std::min(a.wo, STRIP);
    const int64_t full = a.wo / ws;
    const int64_t rest = a.wo - full * ws;
    if(runHalo(config.bm, config.r, config.s, ws) > config.run
       || (rest > 0 && runHalo(config.bm, config.r, config.s, rest) > config.run)
       || raster * ws + config.bm > INT_LIMIT)
    {
        return std::nullopt;
    }
    const int64_t perStrip = divUp(raster * ws, config.bm);
    const int64_t tiles = full * perStrip + (rest > 0 ? divUp(raster * rest, config.bm) : 0);
    if(tiles > INT_LIMIT || perStrip > INT_LIMIT)
    {
        return std::nullopt;
    }
    DirectTile t;
    t.th = hv;
    t.tw = ws;
    t.ds = perStrip;
    t.tilesW = tiles;
    t.tilesH = 1;
    t.tilesD = 1;
    t.blocks = tiles * a.n * columnBlocks;
    return t;
}

std::optional<DirectPlan> directPlanFor(const ConvProblem& problem,
                                        const DirectConfig& config,
                                        int64_t dispatchUnits,
                                        int xcds,
                                        std::string* why)
{
    const auto decline = [&](const char* reason) -> std::optional<DirectPlan> {
        if(why != nullptr)
        {
            *why = reason;
        }
        return std::nullopt;
    };
    if(dispatchUnits < 1)
    {
        return decline("the device reports no compute units");
    }
    if(config.kd != problem.filter[0] || config.r != problem.filter[1]
       || config.s != problem.filter[2])
    {
        return decline("the config's filter is not the graph's");
    }
    // The config fixes the dilation of the axes the filter spans; line tiles take one-row images, and only they
    // take 1-D graphs.
    if(config.dil != directDilation(problem))
    {
        return decline("the config's dilation is not the graph's");
    }
    const bool oneRow = directOneRow(problem);
    if((config.line != 0 && !oneRow) || (config.line == 0 && problem.spatialRank == 1))
    {
        return decline("line tiles take one-row images, and only they take 1-D graphs");
    }
    // Channels-first halo tiles: both activations packed channels-first, input rows of whole 2-element runs,
    // outputs at least 8 columns wide.
    if(config.cf != 0 && !config.rows()
       && (!inputOf(problem, directFormOf(problem)).channelsFirst()
           || !outputOf(problem, directFormOf(problem)).channelsFirst()
           || directFormOf(problem).wi % 2 != 0 || directFormOf(problem).wo < 8))
    {
        return decline(
            "a channels-first halo config needs packed channels-first activations, even input "
            "rows and outputs 8 columns wide");
    }
    const auto a = directFormOf(problem);
    const int64_t elementBytes = elementBytesOf(config.dtype);
    const int64_t operandBytes = elementBytesOf(config.xt);
    const int64_t reduction = a.c * (config.math != 0 ? 3 : 1);
    const int64_t columns = config.columns();
    const int64_t columnBlocks = divUp(a.k, columns);
    const int64_t chunks = divUp(reduction, config.bc);
    DirectPlan plan;
    plan.cpad = chunks * config.bc;
    plan.kpad = columnBlocks * columns;
    plan.chunks = chunks;
    plan.cps = chunks;
    const int64_t taps = static_cast<int64_t>(config.kd) * config.r * config.s;
    const auto weightElems = pack_features::checkedMultiply(taps * plan.cpad, plan.kpad);
    if(reduction % config.vec != 0)
    {
        return decline("the channel vector does not divide the reduction channels");
    }
    if(columnBlocks > MAX_GRID_YZ || plan.cpad > INT_LIMIT || !weightElems.has_value()
       || *weightElems >= INT_LIMIT || *weightElems * operandBytes >= BUFFER_LIMIT)
    {
        return decline("the formatted weights pass the 31-bit buffer");
    }
    std::optional<DirectTile> tile;
    if(config.rows())
    {
        // A fixed tile of one output plane; at most bpu blocks per dispatch unit walk the tiles. A 2-D
        // config takes 2-D problems. A line tile is wp pw segments of 16 wq columns of the one row.
        if(config.vec * operandBytes != 16 || (config.kd == 1 && (a.dout != 1 || a.di != 1)))
        {
            return decline("a rows config needs 16-byte channel granules and a 2-D problem");
        }
        // Channels-first rows read and write both activations in place: both packed channels-first, input rows
        // of whole dwords (16-byte runs where gfx950 cf 1 fetches them: the descriptor's applicability).
        if(config.cf != 0
           && (!inputOf(problem, a).channelsFirst() || !outputOf(problem, a).channelsFirst()
               || (a.wi * operandBytes) % 4 != 0))
        {
            return decline(
                "a channels-first rows config needs packed channels-first activations and rows "
                "of whole dwords");
        }
        DirectTile t;
        t.th = config.line != 0 ? 1 : static_cast<int64_t>(config.wp) * config.pw;
        t.tw = config.line != 0 ? static_cast<int64_t>(config.wp) * config.pw * config.wq * 16
                                : static_cast<int64_t>(config.wq) * 16 / config.un;
        t.ds = 1;
        t.tilesW = divUp(a.wo, t.tw);
        t.tilesH = divUp(a.ho, t.th);
        t.tilesD = 1;
        t.blocks = t.tilesW * t.tilesH * divUp(a.n, config.un) * a.dout * columnBlocks;
        if(t.blocks > INT_LIMIT)
        {
            return decline("the tile count passes 32 bits");
        }
        // gfx950 16-bit rows tiles smaller than the 16 x 32 x 128 reference tile serve tail-bound grids: past
        // 8 persistent rounds the large tile is ahead, so they decline. Tiles compare by the output channels
        // they compute, and bpu resident blocks as one bpu times larger tile.
        constexpr int64_t LARGE_PIXELS = int64_t{16} * 32;
        constexpr int64_t LARGE_CHANNELS = 128;
        constexpr int64_t SMALL_TILE_ROUNDS = 8;
        const int64_t kBlocked = divUp(a.k, 16) * 16;
        const int64_t refChannels = std::min(LARGE_CHANNELS, kBlocked);
        const int64_t tileChannels
            = kBlocked < LARGE_CHANNELS ? std::min<int64_t>(columns, kBlocked) : columns;
        const int64_t tilePixels = config.line != 0 ? t.tw : t.th * config.wq * 16;
        if(config.split == 0 && config.math == 0 && config.cf == 0 && config.atom == "mfma16x32"
           && tilePixels * tileChannels * config.bpu < LARGE_PIXELS * refChannels
           && t.blocks > SMALL_TILE_ROUNDS * dispatchUnits)
        {
            return decline("a small gfx950 rows tile past 8 persistent rounds");
        }
        tile = t;
    }
    else if(config.zring())
    {
        // bm / 16 rows x 16 columns of every output plane; the units are (tile, output plane) pairs, at least
        // ZRING_MIN_PLANES a dispatch unit, one block per unit. With edges (an output plane not whole tiles) the
        // whole 16-column strips (tilesW) take tilesH tile rows each and the columns left over take tilesD
        // narrow tiles: wave row 0's bm / 16 / wm fragments, each 16 / rem rows of the rem columns. Reduction
        // channels in whole stages, output channels a multiple of the 4-channel store, an output plane inside
        // the 31-bit window its stores address.
        const int64_t outPlaneBytes = a.ho * a.wo * a.k * elementBytes;
        if(a.c % config.bc != 0 || a.k % 4 != 0 || outPlaneBytes >= BUFFER_LIMIT)
        {
            return decline(
                "a z-ring tile needs whole channel stages, output channels in fours and an output "
                "plane under 2 GiB");
        }
        DirectTile t;
        t.th = config.bm / 16;
        t.tw = 16;
        t.ds = a.dout;
        t.tilesW = divUp(a.wo, t.tw);
        t.tilesH = divUp(a.ho, t.th);
        t.tilesD = 1;
        int64_t tilesPer = t.tilesW * t.tilesH;
        plan.edges = a.wo % 16 != 0 || a.ho % t.th != 0;
        if(plan.edges)
        {
            const int64_t rem = a.wo % 16;
            t.tilesW = a.wo / 16;
            t.tilesD
                = rem > 0
                      ? divUp(a.ho, static_cast<int64_t>(config.bm / 16 / config.wm) * (16 / rem))
                      : 0;
            tilesPer = t.tilesW * t.tilesH + t.tilesD;
        }
        const int64_t units = tilesPer * a.n * columnBlocks * a.dout;
        if(units > INT_LIMIT || units < ZRING_MIN_PLANES * dispatchUnits)
        {
            return decline("a z-ring grid of too few (tile, plane) units a dispatch unit");
        }
        t.blocks = units;
        tile = t;
    }
    else
    {
        tile = config.run != 0 ? directRunTileFor(a, config, columnBlocks)
                               : directTileFor(a, config, columnBlocks, dispatchUnits);
    }
    if(!tile.has_value())
    {
        return decline("no tile within the config's halo bound");
    }
    plan.tile = *tile;
    // The default build addresses each image through one buffer of 31-bit offsets: the input image as the
    // graph holds it and as the kernel reads it (3C bf16 channels for three-bf16). Past that the K2_LARGE
    // build, whose loads address bounded windows from 64-bit bases. A batch-unfold tile (un > 1) reads its un
    // images through one buffer.
    const int64_t pixels = a.di * a.hi * a.wi;
    // A z-ring also stores through one buffer of the output image.
    const int64_t outImageBytes = a.dout * a.ho * a.wo * a.k * elementBytes;
    const bool fits
        = pixels * a.c * elementBytes < BUFFER_LIMIT
          && pixels * reduction * operandBytes * std::max<int64_t>(1, config.un) < BUFFER_LIMIT
          && (!config.zring() || outImageBytes < BUFFER_LIMIT);
    if(!fits
       && (inputWindowBytes(a, config, *tile, reduction, operandBytes) >= BUFFER_LIMIT
           || (config.rows() && a.di * a.hi > INT_LIMIT)))
    {
        return decline("an input window of 2 GiB or more");
    }
    plan.large = !fits;
    if(config.rows())
    {
        plan.rowsGrid = std::min<int64_t>(tile->blocks, dispatchUnits * config.bpu);
    }
    else if(config.zring())
    {
        // One block per unit; the kernel splits the units into balanced ranges by its grid size.
        plan.rowsGrid = std::min<int64_t>(tile->blocks, dispatchUnits);
    }
    else
    {
        const int64_t gridX = tile->tilesW * tile->tilesH * tile->tilesD * a.n;
        const int64_t threads
            = config.fma() ? config.threads
                           : static_cast<int64_t>(config.wm) * config.wn
                                 * (config.atom == "wmma" || config.atom == "wmma125" ? 32 : 64);
        if(gridX > INT_LIMIT || gridX * threads > UINT_LIMIT)
        {
            return decline("the grid passes one dispatch");
        }
    }
    if(config.math != 0 && problem.n * pixels > INT_LIMIT)
    {
        return decline("the three-bf16 split's pixel count passes 32 bits");
    }
    plan.splits = 1;
    if(config.split != 0 && config.rows())
    {
        // Rows (persistent blocks): split-C only where the tiles leave three quarters of the units idle (it
        // measured 1.4x at 40 tiles, 0.7-0.9x at 128-250), 2+ chunks a split, at most 16 splits.
        const int64_t splits = std::min(
            {MAX_SPLITS, chunks / 2, divUp(dispatchUnits, std::max<int64_t>(1, tile->blocks))});
        if(tile->blocks * 4 > dispatchUnits || splits < 2)
        {
            return decline("a rows split-C config serves only grids that leave most units idle");
        }
        plan.cps = divUp(chunks, splits);
        plan.splits = divUp(chunks, plan.cps);
        plan.rowsGrid = std::min<int64_t>(tile->blocks * plan.splits, dispatchUnits * config.bpu);
    }
    else if(config.split != 0)
    {
        // Split only an under-filled grid: below 2 blocks a unit, 2+ chunks a split, at most 16. A grid that
        // needs no split declines: the config's split-0 twin runs the same tile in one launch.
        const int64_t wanted = 2 * dispatchUnits;
        const int64_t splits = tile->blocks < wanted && chunks >= 4
                                   ? std::min({MAX_SPLITS, chunks / 2, divUp(wanted, tile->blocks)})
                                   : 1;
        if(splits < 2)
        {
            return decline(
                "the grid fills the device without a split (the split-0 twin serves it)");
        }
        plan.cps = divUp(chunks, splits);
        plan.splits = divUp(chunks, plan.cps);
    }
    plan.xcds = !config.zring() && (config.rows() || plan.splits == 1) && xcds > 1 ? xcds : 0;
    plan.xcdRun
        = plan.xcds > 1 ? static_cast<int>(std::max<int64_t>(1, 2 * dispatchUnits / plan.xcds)) : 0;
    // Channels-first rows read and write the graph's packed channels-first activations in place.
    plan.stageIn = config.cf == 0 && !inputOf(problem, a).channelsLast();
    plan.stageOut = config.cf == 0 && !outputOf(problem, a).channelsLast();
    // Split-C into an output that is not packed channels-last reduces into the staged channels-last copy (whole
    // 16-byte runs, full-lane rows) and the copy-out moves it, as the original: reducing straight through
    // channels-first strides scatters every store HW elements apart.
    return plan;
}

ConvPlan directLaunches(const ConvProblem& problem,
                        const DirectConfig& config,
                        const DirectPlan& plan,
                        const KernelDefinition& kernel)
{
    ConvPlan out;
    const auto a = directFormOf(problem);
    const int64_t elementBytes = elementBytesOf(config.dtype);
    const int64_t operandBytes = elementBytesOf(config.xt);
    const int64_t reduction = a.c * (config.math != 0 ? 3 : 1);
    const int64_t taps = static_cast<int64_t>(config.kd) * config.r * config.s;
    const auto in = inputOf(problem, a);
    const auto output = outputOf(problem, a);
    const int64_t pixels = a.n * a.di * a.hi * a.wi;
    if(plan.stageIn)
    {
        out.workspace.push_back({"x_cl", in.elements() * elementBytes});
    }
    if(plan.stageOut)
    {
        out.workspace.push_back({"y_cl", output.elements() * elementBytes});
    }
    out.workspace.push_back({"wf", taps * plan.cpad * plan.kpad * operandBytes});
    const int64_t outElems = output.elements();
    if(plan.splits > 1)
    {
        out.workspace.push_back({"partials", plan.splits * outElems * 4});
    }
    if(config.math != 0)
    {
        out.workspace.push_back({"xs", pixels * reduction * 2});
    }
    // The forward form's input and output as the convolution reads and writes them.
    PointerBinding x{"x", in.operand, plan.stageIn ? "x_cl" : ""};
    const PointerBinding y{"y", output.operand, plan.stageOut ? "y_cl" : ""};
    if(plan.stageIn)
    {
        out.launches.push_back(stagingLaunch("stage_in", in, "x_cl", true, config.dtype));
    }
    ConvLaunch format;
    format.label = "format";
    format.auxiliary = "conv_direct_format";
    const char* form = "mma";
    if(config.rows())
    {
        form = "rows";
    }
    else if(config.math != 0)
    {
        form = "split3";
    }
    format.knobs = {{"src", config.dtype}, {"dst", config.xt}, {"form", std::string(form)}};
    if(config.rows())
    {
        format.knobs["rsplit3"] = config.math != 0;
        // The original's LDS-tiled form (k2rFormatWeights): tiles of 16 fn columns x ka (4 KPL) reduction elements,
        // gathered along the filter's unit-stride channel and stored as whole KPL runs; its grid is a block per 4
        // tiles (the descriptor's). The three-bf16 values stay one element a thread, as the original's.
        const int ka = config.formatGranule();
        if(config.math == 0 && config.fn > 0 && ka % 4 == 0 && (config.dtype == "f32" || ka >= 8)
           && plan.kpad % (16 * config.fn) == 0 && plan.cpad % ka == 0)
        {
            format.knobs["tfn"] = int64_t{config.fn};
            format.knobs["tkpl"] = int64_t{ka / 4};
        }
    }
    format.pointers = {{"w", ConvOperand::W, {}}, {"wf", ConvOperand::W, "wf"}};
    format.ints = {{"ws_k", problem.wStrides[0]},
                   {"ws_c", problem.wStrides[1]},
                   {"ws_t", problem.wStrides[2]},
                   {"ws_r", problem.wStrides[3]},
                   {"ws_s", problem.wStrides[4]},
                   {"k0", problem.k},
                   {"c0", problem.c},
                   {"kd", config.kd},
                   {"r", config.r},
                   {"s", config.s},
                   {"kpad", plan.kpad},
                   {"cpad", plan.cpad},
                   {"ka", config.formatGranule()},
                   {"backward", problem.direction == ConvDirection::FORWARD ? 0 : 1},
                   {"flip", problem.flipFilter ? 1 : 0},
                   {"fn", config.rows() ? config.fn : 1},
                   {"alt", alternatingSign(config) ? config.bc : 0}};
    out.launches.push_back(format);
    if(config.math != 0)
    {
        ConvLaunch split;
        split.label = "split_input";
        split.auxiliary = "conv_tf32_split";
        PointerBinding src = x;
        src.param = "a_src";
        PointerBinding srcB = x;
        srcB.param = "b_src";
        split.pointers
            = {src, {"a_dst", ConvOperand::X, "xs"}, srcB, {"b_dst", ConvOperand::X, "xs"}};
        split.ints = {{"a_outer", pixels},
                      {"a_groups", 1},
                      {"a_cg", a.c},
                      {"a_inner", 1},
                      {"a_pattern", SPLIT_INPUT_PATTERN},
                      {"b_outer", 0},
                      {"b_groups", 1},
                      {"b_cg", 1},
                      {"b_inner", 1},
                      {"b_pattern", 0}};
        out.launches.push_back(split);
        x = {"x", ConvOperand::X, "xs"};
    }
    ConvLaunch main;
    main.label = "main";
    // The per-problem builds (K2_LARGE windows, z-ring edge tiles) are the auxiliary conv_direct_large.
    if(plan.large || plan.edges)
    {
        main.auxiliary = "conv_direct_large";
        main.knobs = variantKnobs(kernel, plan.large, plan.edges);
    }
    PointerBinding ws = y;
    ws.param = "ws";
    if(plan.splits > 1)
    {
        ws = {"ws", ConvOperand::X, "partials"};
    }
    main.pointers = {x, {"w", ConvOperand::W, "wf"}, y, ws};
    const auto& t = plan.tile;
    main.ints = {{"n", a.n},
                 {"c", reduction},
                 {"k", a.k},
                 {"di", a.di},
                 {"hi", a.hi},
                 {"wi", a.wi},
                 {"dout", a.dout},
                 {"ho", a.ho},
                 {"wo", a.wo},
                 {"pad_d", a.pd},
                 {"pad_h", a.ph},
                 {"pad_w", a.pw},
                 {"kpad", plan.kpad},
                 {"ca", plan.cpad / config.formatGranule()},
                 {"th", t.th},
                 {"tw", t.tw},
                 {"ds", t.ds},
                 {"tiles_w", t.tilesW},
                 {"tiles_h", t.tilesH},
                 {"tiles_d", t.tilesD},
                 {"splits", plan.splits},
                 {"cps", plan.cps},
                 {"xcds", plan.xcds},
                 {"xcd_run", plan.xcdRun},
                 {"rows_grid", plan.rowsGrid}};
    out.launches.push_back(main);
    if(plan.splits > 1)
    {
        // Split-C: the partials added in split order (deterministic), rounded once, written through the output's
        // strides (n, d, h, w, k order): the graph's, or the staged channels-last copy's. The fused epilogue runs
        // here, on each summed element.
        ConvLaunch reduce;
        reduce.label = "reduce";
        reduce.auxiliary = "conv_split_reduce";
        reduce.knobs = {{"otype", config.dtype},
                        {"groups", int64_t{1}},
                        {"blend", false},
                        {"depth", int64_t{4}}};
        reduce.pointers = {{"partial", ConvOperand::X, "partials"}, y};
        const auto [on, ok, od, oh, ow] = output.extents;
        // Strides n, k, d, h, w: the staged copy is packed channels-last.
        const Strides os = plan.stageOut ? Strides{od * oh * ow * ok, 1, oh * ow * ok, ow * ok, ok}
                                         : output.strides;
        reduce.ints = {{"e0", 1},
                       {"e1", on},
                       {"e2", od},
                       {"e3", oh},
                       {"e4", ow},
                       {"e5", ok},
                       {"slab", outElems},
                       {"splits", plan.splits},
                       {"y_s0", 0},
                       {"y_s1", os[0]},
                       {"y_s2", os[2]},
                       {"y_s3", os[3]},
                       {"y_s4", os[4]},
                       {"y_s5", os[1]}};
        // A packed channels-last output (the graph's or the staged copy) without a fused epilogue is one run indexed
        // like the partials: rows of the reduce's full lane width (the shared rule), not rows of the k channels.
        splitReduceFullLaneRows(reduce, !problem.epilogue.empty());
        reduce.floats = {{"alpha", 1.0}, {"beta", 0.0}};
        out.launches.push_back(reduce);
    }
    if(plan.stageOut)
    {
        // The convolution writes y's values (the fused epilogue applied there); the copy only moves them.
        out.epilogueLaunch = out.launches.size() - 1;
        out.launches.push_back(stagingLaunch("stage_out", output, "y_cl", false, config.dtype));
    }
    return out;
}

namespace
{

/// What the four engines share: the gates, the planner, one score (the catalog has no preference; autotune
/// and heuristics choose).
struct DirectCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return directAdmits(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        const auto config = directConfigOf(kernel);
        if(!config.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_direct declined "
                                   << kernel.name << ": not a conv_direct knob vector");
            return {};
        }
        std::string why;
        const auto plan = directPlanFor(problem,
                                        *config,
                                        device_units::dispatchUnits(context.deviceProperties),
                                        device_units::xcdCount(context.deviceProperties),
                                        &why);
        if(!plan.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_direct declined " << kernel.name << ": " << why);
            return {};
        }
        return directLaunches(problem, *config, *plan, kernel);
    }
};

/// The kernels' epilogue hook "y": coordinates i1 (n), i5 (k), i2 (d), i3 (h), i4 (w), as conv_split_reduce's.
const EpilogueHook DIRECT_HOOK{"y", {"i1", "i5", "i2", "i3", "i4"}, "i64"};

struct DirectFwd : DirectCommon
{
    static constexpr bool FUSION = true;
    static inline const EpilogueHook EPILOGUE_HOOK = DIRECT_HOOK;
    static constexpr std::string_view ENGINE = "jitkc:conv_direct_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_direct_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

struct DirectBwd : DirectCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_direct_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_direct_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

/// The three-bf16 siblings: fp32 graphs on bf16 atoms (numerical note tensor_core).
struct DirectFwdTf32 : DirectCommon
{
    static constexpr bool FUSION = true;
    static inline const EpilogueHook EPILOGUE_HOOK = DIRECT_HOOK;
    static constexpr std::string_view ENGINE = "jitkc:conv_direct_fwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_direct_fwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

struct DirectBwdTf32 : DirectCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_direct_bwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_direct_bwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfDirect()
{
    return {engineEntry<DirectFwd>(),
            engineEntry<DirectBwd>(),
            engineEntry<DirectFwdTf32>(),
            engineEntry<DirectBwdTf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
