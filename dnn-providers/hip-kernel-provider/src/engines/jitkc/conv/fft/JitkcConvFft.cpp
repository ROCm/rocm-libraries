// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/fft/JitkcConvFft.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvFft.cpp
 * @brief jitkc:conv_fft_{fwd,bwd,wrw}: overlap-save tiled FFT convolution for large filters
 *        (src/engines/jitkc/conv/fft/kernels/conv_fft, a port of the hip kernel provider's CONV_FFT_FWD / _BWD /
 *        _WRW). Each launch is a `stage` of the UKD's own descriptor with its knob vector overlaid
 *        (the knobs a stage does not read set to fixed values, so one code object serves every
 *        config that shares the stage's knobs). Forward and backward data: the filter spectra
 *        once, then per chunk of tiles the data spectra, the per-bin product and the inverse to
 *        the output; backward weights: per chunk the x and dy spectra and their product summed
 *        over tiles (chunk 0 writes, later chunks add, in stream order), then the inverse to dw.
 *        Depthwise: filter + fused transform-multiply-inverse, or partition sums + ordered fold +
 *        inverse. Every sum has one owner and a fixed order: deterministic.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{
namespace fft
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();
/// Global work-items of one launch (grid x threads) stay below 2^32.
constexpr int64_t WORK_ITEM_LIMIT = (int64_t{1} << 32) - 1;
constexpr int64_t LDS_LIMIT_BYTES = int64_t{64} * 1024;
constexpr int64_t COMPLEX_BYTES = 8;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t alignUp(int64_t value)
{
    return divUp(value, WORKSPACE_ALIGNMENT) * WORKSPACE_ALIGNMENT;
}

bool isPow2(int64_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

bool fitsInt(int64_t value)
{
    return value >= 0 && value <= INT_LIMIT;
}

int64_t spanH(const ConvProblem& p)
{
    return (p.filter[1] - 1) * p.dilation[1] + 1;
}

int64_t spanW(const ConvProblem& p)
{
    return (p.filter[2] - 1) * p.dilation[2] + 1;
}

} // namespace

std::optional<FftConfig> configOf(const KernelDefinition& kernel)
{
    FftConfig c;
    try
    {
        c.th = kernel.getIntMetadata("th");
        c.tw = kernel.getIntMetadata("tw");
        c.pb = kernel.getIntMetadata("pb");
        c.tb = kernel.getIntMetadata("tb");
        c.gn = kernel.getIntMetadata("gn");
        c.tm = kernel.getIntMetadata("tm");
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
    const bool thOk = c.th == 1 || (isPow2(c.th) && c.th >= 8 && c.th <= 64);
    const bool twOk = isPow2(c.tw) && c.tw >= 8 && c.tw <= 64;
    if(!thOk || !twOk || c.pb < 1 || (c.th == 1 && c.pb % 2 != 0))
    {
        return std::nullopt;
    }
    if(c.pb * c.bins() * COMPLEX_BYTES > LDS_LIMIT_BYTES)
    {
        return std::nullopt;
    }
    const int64_t pairs = c.th == 1 ? c.pb / 2 : c.pb * c.th / 2;
    if(c.tb < 64 || c.tb > 256 || c.tb % 64 != 0 || c.tb < pairs)
    {
        return std::nullopt;
    }
    if(c.gn != 16 && c.gn != 32 && c.gn != 64)
    {
        return std::nullopt;
    }
    if(c.tm != 4 && (c.tm != 8 || c.gn != 64))
    {
        return std::nullopt;
    }
    return c;
}

int64_t workspaceCapBytes()
{
    const char* value = std::getenv("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP");
    if(value != nullptr)
    {
        char* end = nullptr;
        const unsigned long long bytes = std::strtoull(value, &end, 10);
        if(end != value && *end == '\0' && bytes >= 4096 && bytes <= (1ULL << 62))
        {
            return std::min(static_cast<int64_t>(bytes), WORKSPACE_CAP_LIMIT);
        }
    }
    return WORKSPACE_CAP_BYTES;
}

bool nonFiniteFallbackEnabled()
{
    const char* value = std::getenv("HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX");
    return value != nullptr && std::string_view(value) == "1";
}

bool admissionFloorEnabled()
{
    const char* value = std::getenv("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR");
    return value == nullptr || std::string_view(value) != "0";
}

bool isDepthwise(const ConvProblem& problem)
{
    return problem.c == problem.groups && problem.k == problem.groups;
}

double fftAdvantage(const ConvProblem& problem, const FftConfig& config)
{
    const int64_t oh = config.th == 1 ? 1 : config.th - spanH(problem) + 1;
    const int64_t ow = config.tw - spanW(problem) + 1;
    if(oh < 1 || ow < 1)
    {
        return 0.0;
    }
    // Per output point (and contracted channel pair): direct r s, FFT 4 F / (oh ow) a tile,
    // counting the partial edge tiles.
    const double tiles = static_cast<double>(divUp(problem.out[1], oh))
                         * static_cast<double>(divUp(problem.out[2], ow));
    const double direct = static_cast<double>(problem.out[1]) * static_cast<double>(problem.out[2])
                          * static_cast<double>(problem.filter[1])
                          * static_cast<double>(problem.filter[2]);
    double perTile = 4.0 * static_cast<double>(config.bins());
    if(isDepthwise(problem))
    {
        const double points = static_cast<double>(config.th) * static_cast<double>(config.tw);
        perTile += 2.0 * 2.5 * points * std::log2(points);
    }
    return direct / (perTile * tiles);
}

int64_t FftPlan::dataGrid(int64_t channels, int64_t groups) const
{
    return divUp(chunk, config.pb) * groups * channels;
}

namespace
{

double admissionRatio(const ConvProblem& problem)
{
    if(isDepthwise(problem))
    {
        return ADMIT_RATIO_DEPTHWISE;
    }
    return problem.dataType == data_objects::DataType::FLOAT ? ADMIT_RATIO : ADMIT_RATIO_16BIT;
}

bool gridOk(int64_t grid, int64_t threads)
{
    return grid >= 1 && grid <= INT_LIMIT && grid * threads <= WORK_ITEM_LIMIT;
}

/// The depthwise path's workspace and grids (planFft's tail for one-channel groups).
std::optional<FftPlan>
    depthwisePlan(FftPlan plan, bool wrw, int64_t groups, int64_t dispatchUnits, std::string& why)
{
    // The backward-weights kernel holds the x and the dy spectra of its tiles at once.
    if(wrw && 2 * plan.config.pb * plan.bins * COMPLEX_BYTES > LDS_LIMIT_BYTES)
    {
        why = "two spectra a tile past 64 KiB of LDS";
        return std::nullopt;
    }
    const int64_t pb = plan.config.pb;
    plan.chunks = 1;
    plan.chunk = plan.tiles;
    const auto spectra = pack_features::checkedProduct({groups, plan.bins, COMPLEX_BYTES});
    if(!spectra.has_value())
    {
        why = "spectra past 64 bits";
        return std::nullopt;
    }
    plan.fixedBytes = *spectra;
    plan.aBytes = 0;
    plan.bBytes = 0;
    // nanfix: the dw stage marks its tiles in LDS; backward weights marks them for its wfix stage and
    // accumulates the marked tiles' direct sums (G x R x S f32).
    plan.nanfix = nonFiniteFallbackEnabled();
    plan.flagsBytes = plan.nanfix && wrw ? (groups * plan.tiles + 1) * int64_t{4} : 0;
    plan.dwfixBytes = plan.nanfix && wrw ? groups * plan.taps * int64_t{4} : 0;
    plan.filterGrid = groups; // fwd / bwd filter transform; wrw inverse (one filter a group)
    if(wrw)
    {
        // Enough partitions that groups x partitions blocks fill the device four times over; each
        // partition a whole number of transform blocks.
        const int64_t units = dispatchUnits > 0 ? dispatchUnits : 64;
        const int64_t blocks = divUp(plan.tiles, pb);
        const int64_t parts = std::clamp<int64_t>(divUp(4 * units, groups), 1, blocks);
        plan.tilesPerPart = divUp(blocks, parts) * pb;
        plan.parts = divUp(plan.tiles, plan.tilesPerPart);
        plan.aBytes = plan.parts * plan.fixedBytes;
        plan.productGridPerChunk = groups * plan.parts; // the partial-sum launch
    }
    else
    {
        plan.productGridPerChunk = groups * divUp(plan.tiles, pb); // the fused launch
    }
    if(alignUp(alignUp(plan.fixedBytes) + plan.aBytes) > workspaceCapBytes())
    {
        why = "spectra past the workspace cap";
        return std::nullopt;
    }
    const int64_t foldGrid = divUp(groups * plan.bins, 256);
    for(const int64_t grid : {plan.filterGrid, plan.productGridPerChunk, foldGrid})
    {
        if(!gridOk(grid, 256))
        {
            why = "a grid past 32 bits";
            return std::nullopt;
        }
    }
    return plan;
}

} // namespace

std::optional<FftPlan> planFft(const ConvProblem& problem,
                               const FftConfig& config,
                               int64_t dispatchUnits,
                               std::string& why)
{
    if(problem.spatialRank != 1 && problem.spatialRank != 2)
    {
        why = "3-D";
        return std::nullopt;
    }
    if(problem.stride[0] != 1 || problem.stride[1] != 1 || problem.stride[2] != 1)
    {
        why = "a stride above 1";
        return std::nullopt;
    }
    const bool depthwise = isDepthwise(problem);
    // One product tile for the depthwise path (it has no product): the gn twins are not offered.
    if(depthwise && (config.gn != 64 || config.tm != 4))
    {
        why = "the depthwise path takes the gn 64 / tm 4 configs only";
        return std::nullopt;
    }
    if(config.th == 1 && spanH(problem) != 1)
    {
        why = "a 1-D transform for a filter taller than one row";
        return std::nullopt;
    }
    FftPlan plan;
    plan.config = config;
    plan.depthwise = depthwise;
    plan.bins = config.bins();
    plan.taps = problem.filter[1] * problem.filter[2];
    plan.oh = config.th == 1 ? 1 : config.th - spanH(problem) + 1;
    plan.ow = config.tw - spanW(problem) + 1;
    if(plan.oh < 1 || plan.ow < 1)
    {
        why = "the dilated filter does not fit the transform";
        return std::nullopt;
    }
    if(admissionFloorEnabled()
       && (problem.multiplyAccumulates < ADMIT_MIN_MACS
           || fftAdvantage(problem, config) < admissionRatio(problem)))
    {
        why = "below the FFT admission floor";
        return std::nullopt;
    }
    const bool bwd = problem.direction == ConvDirection::BACKWARD_DATA;
    const bool wrw = problem.direction == ConvDirection::BACKWARD_WEIGHTS;
    const int64_t groups = problem.groups;
    const int64_t cg = problem.c / groups;
    const int64_t kg = problem.k / groups;
    plan.dstH = bwd ? problem.in[1] : problem.out[1];
    plan.dstW = bwd ? problem.in[2] : problem.out[2];
    plan.ca = bwd ? kg : cg;
    plan.cb = bwd ? cg : kg;
    plan.tilesH = divUp(plan.dstH, plan.oh);
    plan.tilesW = divUp(plan.dstW, plan.ow);
    const auto tiles = pack_features::checkedProduct({problem.n, plan.tilesH, plan.tilesW});
    if(!tiles.has_value() || !fitsInt(*tiles))
    {
        why = "tiles past 32 bits";
        return std::nullopt;
    }
    plan.tiles = *tiles;
    if(depthwise)
    {
        return depthwisePlan(plan, wrw, groups, dispatchUnits, why);
    }

    const auto fixedElems = pack_features::checkedProduct({groups, plan.bins, plan.ca, plan.cb});
    const auto perTileElems = pack_features::checkedProduct({groups, plan.bins, plan.ca + plan.cb});
    if(!fixedElems.has_value() || !perTileElems.has_value()
       || !pack_features::checkedMultiply(*fixedElems, COMPLEX_BYTES).has_value()
       || !pack_features::checkedMultiply(*perTileElems, COMPLEX_BYTES).has_value())
    {
        why = "spectra past 64 bits";
        return std::nullopt;
    }
    plan.fixedBytes = *fixedElems * COMPLEX_BYTES;
    const int64_t cap = workspaceCapBytes();
    if(plan.fixedBytes > cap / 2)
    {
        why = "filter spectra past half the workspace cap";
        return std::nullopt;
    }
    const int64_t perTile = *perTileElems * COMPLEX_BYTES;
    const int64_t room = cap - alignUp(plan.fixedBytes) - 2 * WORKSPACE_ALIGNMENT;
    const int64_t fit = room / perTile;
    // Chunks of fewer than 64 tiles (or the whole problem) would launch too often to pay.
    if(fit < std::min<int64_t>(plan.tiles, 64))
    {
        why = "a chunk of 64 tiles past the workspace cap";
        return std::nullopt;
    }
    plan.chunks = divUp(plan.tiles, std::min<int64_t>(fit, plan.tiles));
    plan.chunk = divUp(plan.tiles, plan.chunks);
    plan.aBytes = groups * plan.bins * plan.ca * plan.chunk * COMPLEX_BYTES;
    plan.nanfix = nonFiniteFallbackEnabled();
    // Tile marks of a chunk, and the word "some tile of this chunk is marked".
    plan.flagsBytes = plan.nanfix ? (groups * plan.chunk + 1) * int64_t{4} : 0;
    // Backward weights: the marked tiles' direct sums, G x kg x cg x R x S f32.
    plan.dwfixBytes = plan.nanfix && wrw ? groups * plan.ca * plan.cb * plan.taps * int64_t{4} : 0;
    plan.bBytes = groups * plan.bins * plan.cb * plan.chunk * COMPLEX_BYTES;
    if(wrw)
    {
        // The wgrad product: 4096 / gn x channels by gn dy channels a block.
        plan.filterGrid = groups * plan.cb * divUp(plan.ca, config.pb);
        plan.productGridPerChunk
            = groups * plan.bins * divUp(plan.cb, config.gn) * divUp(plan.ca, 4096 / config.gn);
    }
    else
    {
        // The product tile: tm tiles a thread, 256 / (gn / 4) threads along the tiles.
        const int64_t bm = (256 / (config.gn / 4)) * config.tm;
        plan.filterGrid = groups * plan.ca * divUp(plan.cb, config.pb);
        plan.productGridPerChunk
            = groups * plan.bins * divUp(plan.cb, config.gn) * divUp(plan.chunk, bm);
    }
    for(const int64_t grid : {plan.filterGrid,
                              plan.productGridPerChunk,
                              plan.dataGrid(std::max(plan.ca, plan.cb), groups)})
    {
        if(!gridOk(grid, 256))
        {
            why = "a grid past 32 bits";
            return std::nullopt;
        }
    }
    return plan;
}

namespace
{

/// The values every launch binds, by name: the problem's (bindConvArgs) and the per-launch ones,
/// each set for every launch so the argument check of every stage sees all of them.
using Ints = std::map<std::string, int64_t>;

/// A tensor view the kernels read or write: its extents and element strides (n, channel, h, w;
/// the filter (k, c, r, s)).
struct View
{
    ConvOperand operand = ConvOperand::X;
    int64_t h = 0;
    int64_t w = 0;
    int64_t sn = 0;
    int64_t sc = 0;
    int64_t sh = 0;
    int64_t sw = 0;
};

View viewOf(const ConvProblem& p, ConvOperand operand)
{
    View v;
    v.operand = operand;
    const Strides* s = &p.yStrides;
    v.h = p.out[1];
    v.w = p.out[2];
    if(operand == ConvOperand::X)
    {
        s = &p.xStrides;
        v.h = p.in[1];
        v.w = p.in[2];
    }
    else if(operand == ConvOperand::W)
    {
        s = &p.wStrides;
        v.h = p.filter[1];
        v.w = p.filter[2];
    }
    v.sn = (*s)[0];
    v.sc = (*s)[1];
    v.sh = (*s)[3];
    v.sw = (*s)[4];
    return v;
}

void setSrc(Ints& ints, const View& v, int64_t padT, int64_t padL, int64_t validH, int64_t validW)
{
    ints["src_h"] = v.h;
    ints["src_w"] = v.w;
    ints["src_sn"] = v.sn;
    ints["src_sc"] = v.sc;
    ints["src_sh"] = v.sh;
    ints["src_sw"] = v.sw;
    ints["pad_t"] = padT;
    ints["pad_l"] = padL;
    ints["valid_h"] = validH;
    ints["valid_w"] = validW;
}

void setDst(Ints& ints, const View& v)
{
    ints["dst_sn"] = v.sn;
    ints["dst_sc"] = v.sc;
    ints["dst_sh"] = v.sh;
    ints["dst_sw"] = v.sw;
}

/// The pointer params: src, src2, filt, dst on graph tensors; ws_out, ws_a, ws_b, ws_y on
/// workspace regions. Params a stage does not read point at x or at the `fixed` region.
struct Pointers
{
    ConvOperand src = ConvOperand::X;
    ConvOperand src2 = ConvOperand::X;
    ConvOperand dst = ConvOperand::X;
    std::string out = "fixed";
    std::string a = "fixed";
    std::string b = "fixed";
    std::string y = "fixed";
    std::string flags = "flags";

    std::vector<PointerBinding> bindings() const
    {
        return {PointerBinding{"src", src, {}},
                PointerBinding{"src2", src2, {}},
                PointerBinding{"filt", ConvOperand::W, {}},
                PointerBinding{"dst", dst, {}},
                PointerBinding{"ws_out", ConvOperand::X, out},
                PointerBinding{"ws_a", ConvOperand::X, a},
                PointerBinding{"ws_b", ConvOperand::X, b},
                PointerBinding{"ws_y", ConvOperand::X, y},
                PointerBinding{"flags", ConvOperand::X, flags}};
    }
};

/// Knob overlays: each stage fixes the knobs it does not read, so its code object is shared by
/// every config with the same stage knobs. The transform stages ignore the product tile; the
/// products ignore the transform and the element type (they read and write f32 spectra only).
MetadataValues transformKnobs(const std::string& stage)
{
    MetadataValues k;
    k["stage"] = stage;
    k["gn"] = int64_t{64};
    k["tm"] = int64_t{4};
    return k;
}

MetadataValues productKnobs(const std::string& stage)
{
    MetadataValues k;
    k["stage"] = stage;
    k["dtype"] = std::string("f32");
    k["th"] = int64_t{16};
    k["tw"] = int64_t{16};
    k["pb"] = int64_t{8};
    k["tb"] = int64_t{64};
    return k;
}

ConvLaunch launch(const std::string& label,
                  MetadataValues knobs,
                  const Pointers& pointers,
                  const Ints& ints,
                  int64_t blocks)
{
    ConvLaunch l;
    l.label = label;
    l.knobs = std::move(knobs);
    l.pointers = pointers.bindings();
    for(const auto& [name, value] : ints)
    {
        l.ints.emplace_back(name, value);
    }
    l.ints.emplace_back("blocks", blocks);
    return l;
}

} // namespace

ConvPlan launchesOf(const ConvProblem& problem, const FftPlan& plan)
{
    const bool bwd = problem.direction == ConvDirection::BACKWARD_DATA;
    const bool wrw = problem.direction == ConvDirection::BACKWARD_WEIGHTS;
    const auto& cfg = plan.config;
    const int64_t groups = problem.groups;
    const int64_t flip = problem.flipFilter ? 1 : 0;
    const View x = viewOf(problem, ConvOperand::X);
    const View w = viewOf(problem, ConvOperand::W);
    const View y = viewOf(problem, ConvOperand::Y);

    Ints base;
    for(const char* name :
        {"chans",   "src_h",    "src_w",      "pad_t",   "pad_l",         "valid_h",
         "valid_w", "src_sn",   "src_sc",     "src_sh",  "src_sw",        "src2_h",
         "src2_w",  "valid2_h", "valid2_w",   "src2_sn", "src2_sc",       "src2_sh",
         "src2_sw", "dst_sn",   "dst_sc",     "dst_sh",  "dst_sw",        "p0",
         "pc",      "pc_grid",  "accumulate", "parts",   "tiles_per_part"})
    {
        base[name] = 0;
    }
    base["G"] = groups;
    base["R"] = problem.filter[1];
    base["S"] = problem.filter[2];
    base["dil_h"] = problem.dilation[1];
    base["dil_w"] = problem.dilation[2];
    // Backward data correlates dy with the reflected filter; convolution mode reflects again.
    base["reflect"] = bwd ? 1 - flip : flip;
    base["ca"] = plan.ca;
    base["cb"] = plan.cb;
    base["dst_h"] = plan.dstH;
    base["dst_w"] = plan.dstW;
    base["oh"] = plan.oh;
    base["ow"] = plan.ow;
    base["tiles_h"] = plan.tilesH;
    base["tiles_w"] = plan.tilesW;
    base["bins"] = plan.bins;
    base["flt_sk"] = problem.wStrides[0];
    base["flt_sc"] = problem.wStrides[1];
    base["flt_sr"] = problem.wStrides[3];
    base["flt_ss"] = problem.wStrides[4];

    ConvPlan out;
    out.workspace = {WorkspaceRegion{"fixed", plan.fixedBytes},
                     WorkspaceRegion{"spec_a", plan.aBytes},
                     WorkspaceRegion{"spec_b", plan.bBytes},
                     WorkspaceRegion{"flags", plan.flagsBytes},
                     WorkspaceRegion{"dwfix", plan.dwfixBytes}};
    // The non-finite fallback's stages (filter clears the marks, data sets them, output and dw read
    // them); the products never see it.
    const auto tk = [&plan](const std::string& stage) {
        auto knobs = transformKnobs(stage);
        if(plan.nanfix)
        {
            knobs["nanfix"] = true;
        }
        return knobs;
    };
    const auto pk = [&plan](const std::string& stage) {
        auto knobs = productKnobs(stage);
        if(plan.nanfix && stage == "wgrad")
        {
            knobs["nanfix"] = true;
        }
        return knobs;
    };
    // nanfix, backward weights: the clear at the start of a plan, and each chunk's direct sums of its
    // marked tiles (x windows at the graph's padding, dy tiles unpadded).
    const int64_t dwElements = groups * plan.ca * plan.cb * plan.taps;
    const auto clearLaunch = [&](int64_t pcGrid) {
        Ints clear = base;
        clear["pc_grid"] = pcGrid;
        Pointers cp;
        cp.out = "dwfix";
        const int64_t words = std::max(groups * pcGrid + 1, dwElements);
        return launch(
            "nf_clear", tk("nf_clear"), cp, clear, std::clamp<int64_t>(divUp(words, 256), 1, 4096));
    };
    const auto fixLaunch = [&](const Ints& args, const std::string& tag) {
        Ints fix = args;
        setSrc(fix, x, problem.prePadding[1], problem.prePadding[2], cfg.th, cfg.tw);
        fix["src2_h"] = y.h;
        fix["src2_w"] = y.w;
        fix["src2_sn"] = y.sn;
        fix["src2_sc"] = y.sc;
        fix["src2_sh"] = y.sh;
        fix["src2_sw"] = y.sw;
        Pointers fp;
        fp.src = ConvOperand::X;
        fp.src2 = ConvOperand::Y;
        fp.out = "dwfix";
        return launch("wfix" + tag, tk("wfix"), fp, fix, divUp(dwElements, 256));
    };

    if(plan.depthwise && wrw)
    {
        Ints partial = base;
        partial["p0"] = 0;
        partial["pc"] = plan.tiles;
        partial["pc_grid"] = plan.tiles;
        partial["parts"] = plan.parts;
        partial["tiles_per_part"] = plan.tilesPerPart;
        setSrc(partial, x, problem.prePadding[1], problem.prePadding[2], cfg.th, cfg.tw);
        partial["src2_h"] = y.h;
        partial["src2_w"] = y.w;
        partial["src2_sn"] = y.sn;
        partial["src2_sc"] = y.sc;
        partial["src2_sh"] = y.sh;
        partial["src2_sw"] = y.sw;
        partial["valid2_h"] = plan.oh;
        partial["valid2_w"] = plan.ow;
        Pointers pp;
        pp.src = ConvOperand::X;
        pp.src2 = ConvOperand::Y;
        pp.out = "spec_a";
        if(plan.nanfix)
        {
            out.launches.push_back(clearLaunch(plan.tiles));
        }
        out.launches.push_back(
            launch("dw_wgrad", tk("dw_wgrad"), pp, partial, plan.productGridPerChunk));
        if(plan.nanfix)
        {
            out.launches.push_back(fixLaunch(partial, ""));
        }
        Ints fold = base;
        fold["parts"] = plan.parts;
        Pointers fp;
        fp.a = "spec_a";
        fp.y = "fixed";
        MetadataValues foldKnobs = transformKnobs("dw_fold");
        foldKnobs["dtype"] = std::string("f32");
        out.launches.push_back(
            launch("dw_fold", foldKnobs, fp, fold, divUp(groups * plan.bins, 256)));
        Ints inverse = base;
        inverse["reflect"] = flip;
        setDst(inverse, w);
        Pointers ip;
        ip.dst = ConvOperand::W;
        ip.y = "fixed";
        ip.out = "dwfix";
        out.launches.push_back(launch("wgrad_out", tk("wgrad_out"), ip, inverse, plan.filterGrid));
        return out;
    }
    if(plan.depthwise)
    {
        Pointers fp;
        fp.out = "fixed";
        out.launches.push_back(
            launch("filter", transformKnobs("filter"), fp, base, plan.filterGrid));
        Ints fused = base;
        fused["p0"] = 0;
        fused["pc"] = plan.tiles;
        fused["pc_grid"] = plan.tiles;
        const View& src = bwd ? y : x;
        setSrc(fused,
               src,
               bwd ? spanH(problem) - 1 - problem.prePadding[1] : problem.prePadding[1],
               bwd ? spanW(problem) - 1 - problem.prePadding[2] : problem.prePadding[2],
               cfg.th,
               cfg.tw);
        setDst(fused, bwd ? x : y);
        Pointers dp;
        dp.src = src.operand;
        dp.dst = bwd ? ConvOperand::X : ConvOperand::Y;
        dp.b = "fixed";
        out.launches.push_back(launch("dw", tk("dw"), dp, fused, plan.productGridPerChunk));
        out.epilogueLaunch = 1;
        return out;
    }
    if(wrw)
    {
        if(plan.nanfix)
        {
            out.launches.push_back(clearLaunch(plan.chunk));
        }
        for(int64_t chunk = 0; chunk < plan.chunks; ++chunk)
        {
            Ints args = base;
            args["p0"] = chunk * plan.chunk;
            args["pc"] = std::min(plan.chunk, plan.tiles - chunk * plan.chunk);
            args["pc_grid"] = plan.chunk;
            const std::string tag = "[" + std::to_string(chunk) + "]";
            Ints dx = args; // x windows: th x tw, at the graph's padding
            setSrc(dx, x, problem.prePadding[1], problem.prePadding[2], cfg.th, cfg.tw);
            dx["chans"] = plan.ca;
            Pointers xp;
            xp.src = ConvOperand::X;
            xp.out = "spec_a";
            out.launches.push_back(
                launch("data_x" + tag, tk("data"), xp, dx, plan.dataGrid(plan.ca, groups)));
            Ints dd = args; // dy windows: the oh x ow tile, zero-padded
            setSrc(dd, y, 0, 0, plan.oh, plan.ow);
            dd["chans"] = plan.cb;
            Pointers yp;
            yp.src = ConvOperand::Y;
            yp.out = "spec_b";
            out.launches.push_back(
                launch("data_dy" + tag, tk("data"), yp, dd, plan.dataGrid(plan.cb, groups)));
            Ints product = args;
            product["accumulate"] = chunk > 0 ? 1 : 0;
            Pointers pp;
            pp.a = "spec_a";
            pp.b = "spec_b";
            pp.y = "fixed";
            out.launches.push_back(
                launch("wgrad" + tag, pk("wgrad"), pp, product, plan.productGridPerChunk));
            if(plan.nanfix)
            {
                out.launches.push_back(fixLaunch(args, tag));
            }
        }
        Ints inverse = base;
        inverse["reflect"] = flip;
        setDst(inverse, w);
        Pointers ip;
        ip.dst = ConvOperand::W;
        ip.y = "fixed";
        ip.out = "dwfix";
        out.launches.push_back(launch("wgrad_out", tk("wgrad_out"), ip, inverse, plan.filterGrid));
        return out;
    }

    Pointers fp;
    fp.out = "fixed";
    Ints filter = base;
    filter["pc_grid"] = plan.chunk; // the fallback clears G x a full chunk of tile marks
    out.launches.push_back(launch("filter", tk("filter"), fp, filter, plan.filterGrid));
    const View& src = bwd ? y : x;
    for(int64_t chunk = 0; chunk < plan.chunks; ++chunk)
    {
        Ints args = base;
        args["p0"] = chunk * plan.chunk;
        args["pc"] = std::min(plan.chunk, plan.tiles - chunk * plan.chunk);
        args["pc_grid"] = plan.chunk;
        const std::string tag = "[" + std::to_string(chunk) + "]";
        Ints data = args;
        // Backward data reads dy at (filter span - 1 - pre-padding) before each dx tile.
        setSrc(data,
               src,
               bwd ? spanH(problem) - 1 - problem.prePadding[1] : problem.prePadding[1],
               bwd ? spanW(problem) - 1 - problem.prePadding[2] : problem.prePadding[2],
               cfg.th,
               cfg.tw);
        data["chans"] = plan.ca;
        Pointers dp;
        dp.src = src.operand;
        dp.out = "spec_a";
        out.launches.push_back(
            launch("data" + tag, tk("data"), dp, data, plan.dataGrid(plan.ca, groups)));
        Pointers pp;
        pp.a = "spec_a";
        pp.b = "fixed";
        pp.y = "spec_b";
        out.launches.push_back(
            launch("product" + tag, productKnobs("product"), pp, args, plan.productGridPerChunk));
        // The output stage also gets the data stage's view of src: the fallback correlates it directly.
        Ints output = data;
        output["chans"] = 0;
        setDst(output, bwd ? x : y);
        Pointers op;
        op.src = src.operand;
        op.dst = bwd ? ConvOperand::X : ConvOperand::Y;
        op.y = "spec_b";
        out.launches.push_back(
            launch("output" + tag, tk("output"), op, output, plan.dataGrid(plan.cb, groups)));
        // Each chunk's output pass writes final y values for its own tiles (the tiles partition y,
        // each summed over every channel in one pass), so a fused epilogue runs on every one.
        out.epilogueLaunches.emplace_back(out.launches.size() - 1);
    }
    return out;
}

} // namespace fft

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();

/// What the three engines share.
template <typename Self>
struct FftCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        // The transforms and products are fp32: a compute type of fp32 (or none) only.
        const auto compute = context.graph.getNodeWrapper(0).computeDataType();
        if(compute != data_objects::DataType::UNSET && compute != data_objects::DataType::FLOAT)
        {
            return "compute type other than FLOAT";
        }
        if(problem.spatialRank != 1 && problem.spatialRank != 2)
        {
            return "3-D";
        }
        if(problem.stride[0] != 1 || problem.stride[1] != 1 || problem.stride[2] != 1)
        {
            return "a stride above 1";
        }
        // Element offsets are 64-bit products of i32 strides (a stride past 2^31 elements
        // declines; the original takes 64-bit strides).
        for(size_t a = 0; a < TENSOR_DIMS; ++a)
        {
            if(problem.xStrides.at(a) > INT_LIMIT || problem.wStrides.at(a) > INT_LIMIT
               || problem.yStrides.at(a) > INT_LIMIT)
            {
                return "a tensor stride past 32 bits";
            }
        }
        return {};
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    /// The config's launches, or no launch (declined at kernel match) when the config does not
    /// serve the problem.
    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        const auto config = fft::configOf(kernel);
        if(!config.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(Self::ENGINE << " declined " << kernel.name
                                                << ": malformed config");
            return ConvPlan{};
        }
        const auto planned = fft::planFft(
            problem, *config, device_units::dispatchUnits(context.deviceProperties), why);
        if(!planned.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(Self::ENGINE << " declined " << kernel.name << ": " << why);
            return ConvPlan{};
        }
        return fft::launchesOf(problem, *planned);
    }

private:
    FftCommon() = default;
    friend Self;
};

/// Forward takes a fused pointwise epilogue at the output pass's hook "y" on (n, k, z, p, q),
/// indexed in 32 bits: a per-element operand past 2^31 elements declines.
struct FftFwd : FftCommon<FftFwd>
{
    static constexpr bool FUSION = true;
    static inline const EpilogueHook EPILOGUE_HOOK{"y", {"n", "k", "z", "p", "q"}, "i32"};

    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        for(const auto& operand : problem.epilogue.operands)
        {
            if(operand.largestOffset > INT_LIMIT)
            {
                return "an epilogue operand past 2^31 elements";
            }
        }
        return FftCommon<FftFwd>::admits(problem, context);
    }

    static constexpr std::string_view ENGINE = "jitkc:conv_fft_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_fft_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

struct FftBwd : FftCommon<FftBwd>
{
    static constexpr std::string_view ENGINE = "jitkc:conv_fft_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_fft_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

struct FftWrw : FftCommon<FftWrw>
{
    static constexpr std::string_view ENGINE = "jitkc:conv_fft_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_fft_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfFft()
{
    return {engineEntry<FftFwd>(), engineEntry<FftBwd>(), engineEntry<FftWrw>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
